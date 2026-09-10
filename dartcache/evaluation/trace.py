#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dartcache.evaluation.datasets import case_image_map  # noqa: E402
from dartcache.core.protocol import (  # noqa: E402
    ProtocolConfig,
    case_id_sequence,
    load_protocol_dataset,
    prepare_protocol,
)
from dartcache.methods.rf_inversion.config import (  # noqa: E402
    ARTIFACT_METADATA,
    PROTOCOL_CONFIG,
    TRACE_ARTIFACT_METADATA,
)
PYTHON_BIN = Path(sys.executable)
WEIGHTS_DIR = ROOT / "weights"
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "full_traces"
DEFAULT_PIEBENCH_ROOT = ROOT / "data" / "PIEBench"
DEFAULT_TEDBENCH_ROOT = ROOT / "data" / "TEdBench"
DEFAULT_EDITBENCH_ROOT = ROOT / "data" / "EditBench"


DATASETS = {
    "piebench": {
        "trace_dir": "piebench_full_trace",
        "data_output_dir": "piebench_full",
        "img_config": ROOT / "configs" / "prompt-guided" / "prompt_images.json",
        "shard_prefix": "prompt",
        "prepare": "piebench",
    },
    "tedbench": {
        "trace_dir": "tedbench_full_trace",
        "data_output_dir": "tedbench_full",
        "img_config": None,
        "shard_prefix": "tedbench",
        "prepare": "tedbench",
    },
    "editbench": {
        "trace_dir": "editbench_full_trace",
        "data_output_dir": "editbench_full",
        "img_config": None,
        "shard_prefix": "editbench",
        "prepare": "editbench",
    },
}


def now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_tsv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def parse_ints(text: str) -> list[int]:
    return [int(item) for item in str(text).replace(" ", ",").split(",") if item.strip()]


def dataset_names(text: str) -> list[str]:
    if text == "all":
        return ["piebench", "tedbench", "editbench"]
    names = [item.strip().lower() for item in text.split(",") if item.strip()]
    invalid = [name for name in names if name not in DATASETS]
    if invalid:
        raise SystemExit(f"Unknown datasets: {invalid}")
    return names


def split_shards(items: list[dict[str, Any]], n_shards: int) -> list[list[dict[str, Any]]]:
    base = len(items) // n_shards
    rem = len(items) % n_shards
    shards = []
    start = 0
    for shard_id in range(n_shards):
        size = base + (1 if shard_id < rem else 0)
        shards.append(items[start : start + size])
        start += size
    return shards


def trace_config() -> dict[str, Any]:
    return {
        "params": [
            {
                "use_cache": False,
                "num_inference_steps": 28,
                "cascade_num": 3,
                "fresh_ratio": 0.1,
                "fresh_threshold": 3,
                "soft_fresh_weight": 0.25,
                "tailing_step": 1,
                "strength": 1.0,
                "inv_skip": 1,
                "fwd_skip": 1,
                "eta": 0.7,
                "gamma": 0.7,
                "stop_timestep": 6,
                "mask_timestep": 18,
                "cache_type": "ours_cache",
                "fwd_skip": 1,
            }
        ]
    }


def existing_trace_config_matches(trace_root: Path) -> bool:
    config_path = trace_root / "configs" / "full_trace.json"
    if not config_path.is_file():
        return False
    return load_json(config_path) == trace_config()


def complete_trace_case(trace_root: Path, case_id: int, num_steps: int = 28) -> bool:
    case_dir = trace_root / "pred_tensors" / f"case_{int(case_id)}"
    if not (case_dir / "metadata.json").is_file() or not (case_dir / "inv_ice_trace.json").is_file():
        return False
    expected_steps = {"inversion": range(num_steps - 1), "denoise": range(num_steps)}
    for phase, steps in expected_steps.items():
        phase_dir = case_dir / phase
        if not phase_dir.is_dir():
            return False
        for step in steps:
            if not (phase_dir / f"pred_step_{step:02d}.pt").is_file():
                return False
    return True


def validate_trace(
    trace_root: Path,
    expected_case_ids: list[int],
    calibration_ids: list[int],
) -> dict[str, Any]:
    missing: list[int] = []
    for case_id in calibration_ids:
        if not complete_trace_case(trace_root, case_id):
            missing.append(case_id)
    traced_ids = {
        int(path.name.split("_")[-1])
        for path in (trace_root / "pred_tensors").glob("case_*")
        if path.is_dir()
    }
    unexpected_traces = sorted(traced_ids - set(calibration_ids))
    image_map = case_image_map(trace_root / "images", trace_root / "configs" / "shards")
    missing_references = [case_id for case_id in expected_case_ids if case_id not in image_map]
    result = {
        "validated_at": now_iso(),
        "trace_root": str(trace_root),
        "expected_cases": len(calibration_ids),
        "complete_cases": len(calibration_ids) - len(missing),
        "missing_cases": missing[:100],
        "num_missing_cases": len(missing),
        "expected_reference_cases": len(expected_case_ids),
        "complete_reference_cases": len(expected_case_ids) - len(missing_references),
        "missing_reference_cases": missing_references[:100],
        "unexpected_trace_cases": unexpected_traces[:100],
        "complete": not missing and not missing_references and not unexpected_traces,
        "required_steps": {
            "inversion": list(range(27)),
            "denoise": list(range(28)),
        },
    }
    write_json(trace_root / "trace_validation.json", result)
    if missing or missing_references or unexpected_traces:
        preview = ", ".join(str(case_id) for case_id in missing[:20])
        raise RuntimeError(
            f"Full-computation artifacts incomplete at {trace_root}: "
            f"missing traces={len(missing)} ({preview}), missing references={len(missing_references)}, "
            f"unexpected evaluation traces={len(unexpected_traces)}"
        )
    return result


def prepare_dataset_config(
    dataset: str,
    output_root: Path,
    piebench_root: Path,
    tedbench_root: Path,
    editbench_root: Path,
    python_bin: Path,
    overwrite_data: bool,
) -> Path:
    spec = DATASETS[dataset]
    if spec["prepare"] is None:
        return Path(spec["img_config"])

    data_output_root = output_root / str(spec["data_output_dir"])
    if spec["prepare"] == "piebench":
        prepared_config = data_output_root / "data" / "piebench_images.json"
        if prepared_config.is_file() and not overwrite_data:
            return prepared_config
        payload = load_json(spec["img_config"])
        mapping = load_json(piebench_root / "mapping_file.json")
        mapping_items = list(mapping.values())
        prepared_items = []
        for index, item in enumerate(payload["imgs"]):
            copied = dict(item)
            copied["case_id"] = int(copied.get("case_id", copied.get("global_index", index)))
            copied["global_index"] = int(copied.get("global_index", index))
            mapping_item = mapping_items[copied["case_id"]]
            copied["inversion_prompt"] = str(mapping_item["original_prompt"]).replace("[", "").replace("]", "")
            image_parts = Path(copied["image"]).parts
            mask_parts = Path(copied["mask_image"]).parts
            copied["image"] = str(piebench_root / Path(*image_parts[image_parts.index("annotation_images") :]))
            copied["mask_image"] = str(piebench_root / Path(*mask_parts[mask_parts.index("masks") :]))
            prepared_items.append(copied)
        write_json(prepared_config, {**payload, "imgs": prepared_items})
        return prepared_config

    if spec["prepare"] == "tedbench":
        prepared_config = data_output_root / "data" / "val_100_fullmask_512" / "tedbench_images.json"
        if prepared_config.is_file() and not overwrite_data:
            return prepared_config
        cmd = [
            str(python_bin),
            str(ROOT / "dartcache" / "evaluation" / "prepare_tedbench.py"),
            "--dataset-root",
            str(tedbench_root),
            "--output-root",
            str(data_output_root),
            "--limit",
            "0",
            "--size",
            "512",
        ]
        if overwrite_data:
            cmd.append("--overwrite")
        subprocess.run(cmd, cwd=ROOT, check=True)
        return prepared_config

    if spec["prepare"] == "editbench":
        prepared_config = data_output_root / "data" / "all_all_full_512" / "editbench_images.json"
        if prepared_config.is_file() and not overwrite_data:
            return prepared_config
        cmd = [
            str(python_bin),
            str(ROOT / "dartcache" / "evaluation" / "prepare_editbench.py"),
            "--dataset-root",
            str(editbench_root),
            "--output-root",
            str(data_output_root),
            "--split",
            "all",
            "--prompt-column",
            "full",
            "--limit",
            "0",
            "--size",
            "512",
        ]
        if overwrite_data:
            cmd.append("--overwrite")
        subprocess.run(cmd, cwd=ROOT, check=True)
        return prepared_config

    raise ValueError(f"Unhandled prepare mode for {dataset}: {spec['prepare']}")


def load_items(img_config: Path) -> list[dict[str, Any]]:
    items = load_json(img_config)["imgs"]
    result = []
    for index, item in enumerate(items):
        copied = dict(item)
        copied.setdefault("case_id", index)
        copied.setdefault("global_index", index)
        result.append(copied)
    return result


def prepare_trace_root(
    dataset: str,
    trace_root: Path,
    img_config: Path,
    items: list[dict[str, Any]],
    gpus: list[int],
    python_bin: Path,
    weights_dir: Path,
    extended_pred_tensors: bool,
    protocol_path: Path,
    calibration_ids: list[int],
    evaluation_ids: list[int],
    overwrite: bool,
    resume: bool,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    if trace_root.exists():
        if overwrite:
            shutil.rmtree(trace_root)
        elif not resume:
            raise SystemExit(f"Trace root already exists; pass --overwrite or --resume: {trace_root}")
        elif not existing_trace_config_matches(trace_root):
            raise SystemExit(
                "Existing trace config does not match the current paper-full no-cache trace config. "
                f"Use --overwrite to regenerate a clean trace root: {trace_root}"
            )
        else:
            manifest_path = trace_root / "manifest.json"
            if not manifest_path.is_file():
                raise SystemExit(f"Existing trace root has no versioned manifest: {trace_root}")
            manifest = load_json(manifest_path)
            mismatches = {
                key: (manifest.get(key), expected)
                for key, expected in TRACE_ARTIFACT_METADATA.items()
                if manifest.get(key) != expected
            }
            if mismatches:
                raise SystemExit(f"Stale RF-Inversion trace artifacts in {trace_root}: {mismatches}")
    trace_root.mkdir(parents=True, exist_ok=True)
    write_json(trace_root / "configs" / "full_trace.json", trace_config())
    write_json(trace_root / "calibration_cases.json", calibration_ids)
    write_json(trace_root / "evaluation_cases.json", evaluation_ids)

    if resume:
        try:
            existing_images = case_image_map(trace_root / "images", trace_root / "configs" / "shards")
        except ValueError:
            existing_images = {}
        calibration_set = set(calibration_ids)
        pending_items = [
            item
            for item in items
            if int(item["case_id"]) not in existing_images
            or (
                int(item["case_id"]) in calibration_set
                and not complete_trace_case(trace_root, int(item["case_id"]))
            )
        ]
    else:
        pending_items = list(items)

    shards = split_shards(pending_items, len(gpus))
    config_shards = split_shards(items, len(gpus)) if resume and not pending_items else shards
    prefix = str(DATASETS[dataset]["shard_prefix"])
    for shard_id, shard_items in enumerate(config_shards):
        write_json(trace_root / "configs" / "shards" / f"{prefix}_shard{shard_id}.json", {"imgs": shard_items})

    write_json(
        trace_root / "manifest.json",
        {
            "created_at": now_iso(),
            "root": str(ROOT),
            "dataset": dataset,
            "purpose": "full no-cache prediction tensor and inversion ICE trace",
            **ARTIFACT_METADATA,
            "protocol_path": str(protocol_path),
            "calibration_ids": calibration_ids,
            "evaluation_ids": evaluation_ids,
            "img_config": str(img_config),
            "num_cases": len(items),
            "num_pending_cases": len(pending_items),
            "resume": bool(resume),
            "gpus": gpus,
            "python": str(python_bin),
            "weights_dir": str(weights_dir),
            "seed": 42,
            "num_inference_steps": 28,
            "eta": 0.7,
            "gamma": 0.7,
            "stop_timestep": 6,
            "mask_timestep": 18,
            "use_cache": False,
            "use_predefine": False,
            "inv_compute_steps": None,
            "denoise_full_steps": None,
            "phase_num_steps": None,
            "cpu_offload": False,
            "trace_config": str(trace_root / "configs" / "full_trace.json"),
            "trace_semantics": (
                "all cases save full-reference images; calibration cases only dump "
                "DARTCache risk predictions (inversion u_hat_t, denoising raw_noise_pred)"
            ),
            "extended_pred_tensors": bool(extended_pred_tensors),
            "pred_tensor_layout": "pred_tensors/case_{case_id}/{inversion,denoise}/pred_step_XX.pt",
            "extended_pred_tensor_layout": (
                "pred_tensors/case_{case_id}/{phase}/"
                "{u_t,u_t_cond,dt_u_t,dt_raw_cache_update,u_hat_t,dt_u_hat_t,"
                "raw_noise_pred,v_hat_t,scheduler_model_output,solver_delta,actual_delta}_step_XX.pt"
            ),
            "inversion_ice_trace": "pred_tensors/case_{case_id}/inv_ice_trace.json",
            "images": "images/shard{shard_id}/{output_index:03d}.png",
        },
    )
    return pending_items, shards


def run_shard(
    dataset: str,
    trace_root: Path,
    shard_id: int,
    gpu: int,
    run_tag: str,
    python_bin: Path,
    weights_dir: Path,
    extended_pred_tensors: bool,
    calibration_ids: list[int],
) -> dict[str, Any]:
    prefix = str(DATASETS[dataset]["shard_prefix"])
    out_dir = trace_root / "images" / f"shard{shard_id}"
    log_file = trace_root / "logs" / f"full_trace_{run_tag}_shard{shard_id}.log"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(python_bin),
        str(ROOT / "dartcache" / "methods" / "rf_inversion" / "backend" / "inpaint.py"),
        "--weights_dir",
        str(weights_dir),
        "--config_path",
        str(trace_root / "configs" / "full_trace.json"),
        "--img_config",
        str(trace_root / "configs" / "shards" / f"{prefix}_shard{shard_id}.json"),
        "--output_dir",
        str(out_dir),
        "--use_predefine",
        "0",
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["DARTCACHE_PRED_TENSOR_TRACE_DIR"] = str(trace_root)
    env["DARTCACHE_PRED_TENSOR_CASE_IDS"] = ",".join(str(case_id) for case_id in calibration_ids)
    if extended_pred_tensors:
        env["DARTCACHE_PRED_TENSOR_EXTENDED"] = "1"
    else:
        env.pop("DARTCACHE_PRED_TENSOR_EXTENDED", None)
    env["DARTCACHE_INV_ICE_TRACE_JSONL"] = str(trace_root / "logs" / f"inv_ice_trace_{run_tag}_shard{shard_id}.jsonl")

    start_wall = time.time()
    start_mono = time.monotonic()
    start_iso = now_iso()
    before_images = len(list(out_dir.glob("*.png")))
    with log_file.open("w", encoding="utf-8") as log:
        log.write(f"start_iso={start_iso}\n")
        log.write(f"dataset={dataset}\n")
        log.write(f"gpu={gpu}\n")
        log.write(f"run_tag={run_tag}\n")
        log.write("cmd=" + " ".join(cmd) + "\n")
        log.write(f"DARTCACHE_CPU_OFFLOAD={env.get('DARTCACHE_CPU_OFFLOAD', 'unset')}\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - start_mono
    after_images = len(list(out_dir.glob("*.png")))
    num_images = max(0, after_images - before_images)
    return {
        "dataset": dataset,
        "run_tag": run_tag,
        "shard": shard_id,
        "gpu": gpu,
        "start_iso": start_iso,
        "end_iso": now_iso(),
        "start_epoch": f"{start_wall:.6f}",
        "end_epoch": f"{time.time():.6f}",
        "elapsed_sec": f"{elapsed:.6f}",
        "num_images": num_images,
        "sec_per_image": f"{elapsed / num_images:.6f}" if num_images else "nan",
        "log_file": str(log_file),
        "returncode": proc.returncode,
    }


def run_trace_dataset(args: argparse.Namespace, dataset: str) -> None:
    output_root = Path(args.output_root).expanduser().resolve()
    piebench_root = Path(args.piebench_root).expanduser().resolve()
    tedbench_root = Path(args.tedbench_root).expanduser().resolve()
    editbench_root = Path(args.editbench_root).expanduser().resolve()
    python_bin = Path(args.python).expanduser().resolve()
    weights_dir = Path(args.weights_dir).expanduser().resolve()
    gpus = parse_ints(args.gpus)
    if not gpus:
        raise SystemExit("At least one GPU is required.")

    img_config = prepare_dataset_config(
        dataset,
        output_root=output_root,
        piebench_root=piebench_root,
        tedbench_root=tedbench_root,
        editbench_root=editbench_root,
        python_bin=python_bin,
        overwrite_data=args.overwrite_data,
    )
    items = load_items(img_config)
    protocol_entry = load_protocol_dataset(
        args.protocol_path,
        dataset,
        expected_version=PROTOCOL_CONFIG.version,
    )
    if case_id_sequence(items) != protocol_entry["all_ids"]:
        raise RuntimeError(f"Dataset case IDs no longer match protocol for {dataset}: {args.protocol_path}")
    if args.limit > 0:
        by_id = {int(item["case_id"]): item for item in items}
        calibration_limit = max(1, math.ceil(0.10 * args.limit))
        selected_ids = [
            *protocol_entry["calibration_ids"][:calibration_limit],
            *protocol_entry["evaluation_ids"][: max(0, args.limit - calibration_limit)],
        ]
        items = [by_id[case_id] for case_id in selected_ids]
    selected_ids = case_id_sequence(items)
    selected_set = set(selected_ids)
    calibration_ids = [case_id for case_id in protocol_entry["calibration_ids"] if case_id in selected_set]
    evaluation_ids = [case_id for case_id in protocol_entry["evaluation_ids"] if case_id in selected_set]
    trace_root = output_root / str(DATASETS[dataset]["trace_dir"])
    pending_items, shards = prepare_trace_root(
        dataset=dataset,
        trace_root=trace_root,
        img_config=img_config,
        items=items,
        gpus=gpus,
        python_bin=python_bin,
        weights_dir=weights_dir,
        extended_pred_tensors=args.extended_pred_tensors,
        protocol_path=args.protocol_path,
        calibration_ids=calibration_ids,
        evaluation_ids=evaluation_ids,
        overwrite=args.overwrite,
        resume=args.resume,
    )
    print(
        f"[TRACE] dataset={dataset} cases={len(items)} pending={len(pending_items)} "
        f"gpus={','.join(str(gpu) for gpu in gpus)} root={trace_root}",
        flush=True,
    )
    if not pending_items:
        validate_trace(trace_root, selected_ids, calibration_ids)
        print(f"[TRACE] dataset={dataset} already complete", flush=True)
        return

    rows = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = {
            pool.submit(
                run_shard,
                dataset,
                trace_root,
                shard_id,
                gpu,
                "single",
                python_bin,
                weights_dir,
                args.extended_pred_tensors,
                calibration_ids,
            ): shard_id
            for shard_id, (gpu, shard_items) in enumerate(zip(gpus, shards))
            if shard_items
        }
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(
                f"[TRACE] dataset={dataset} shard={row['shard']} gpu={row['gpu']} "
                f"images={row['num_images']} elapsed={row['elapsed_sec']} rc={row['returncode']} "
                f"log={row['log_file']}",
                flush=True,
            )
    rows.sort(key=lambda row: int(row["shard"]))
    write_tsv(trace_root / "trace_shards.tsv", rows)
    bad = [row for row in rows if int(row["returncode"]) != 0]
    if bad:
        raise RuntimeError(f"Trace failed for dataset={dataset}: {bad}")

    validation = validate_trace(trace_root, selected_ids, calibration_ids)
    print(
        f"[TRACE] dataset={dataset} validated "
        f"{validation['complete_cases']}/{validation['expected_cases']} root={trace_root}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    protocol = subparsers.add_parser("protocol")
    protocol.add_argument("--datasets", default="all")
    protocol.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    protocol.add_argument("--protocol-path", type=Path, required=True)
    protocol.add_argument("--piebench-root", default=str(DEFAULT_PIEBENCH_ROOT))
    protocol.add_argument("--tedbench-root", default=str(DEFAULT_TEDBENCH_ROOT))
    protocol.add_argument("--editbench-root", default=str(DEFAULT_EDITBENCH_ROOT))
    protocol.add_argument("--python", type=Path, default=PYTHON_BIN)
    protocol.add_argument("--overwrite-data", action="store_true")
    protocol.add_argument("--protocol-version", default=PROTOCOL_CONFIG.version)
    protocol.add_argument("--split-seed", type=int, default=PROTOCOL_CONFIG.split_seed)
    protocol.add_argument(
        "--calibration-fraction",
        type=float,
        default=PROTOCOL_CONFIG.calibration_fraction,
    )
    protocol.set_defaults(func=command_protocol)
    trace = subparsers.add_parser("trace")
    trace.add_argument("--datasets", default="all")
    trace.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    trace.add_argument("--protocol-path", type=Path, required=True)
    trace.add_argument("--piebench-root", default=str(DEFAULT_PIEBENCH_ROOT))
    trace.add_argument("--tedbench-root", default=str(DEFAULT_TEDBENCH_ROOT))
    trace.add_argument("--editbench-root", default=str(DEFAULT_EDITBENCH_ROOT))
    trace.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    trace.add_argument("--python", type=Path, default=PYTHON_BIN)
    trace.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    trace.add_argument("--limit", type=int, default=0)
    trace.add_argument("--extended-pred-tensors", action="store_true")
    trace.add_argument("--overwrite", action="store_true")
    trace.add_argument("--resume", action="store_true")
    trace.add_argument("--overwrite-data", action="store_true")
    trace.set_defaults(func=command_trace)
    return parser.parse_args()


def command_trace(args: argparse.Namespace) -> None:
    for dataset in dataset_names(args.datasets):
        run_trace_dataset(args, dataset)


def command_protocol(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root).expanduser().resolve()
    datasets = {}
    for dataset in dataset_names(args.datasets):
        img_config = prepare_dataset_config(
            dataset,
            output_root=output_root,
            piebench_root=Path(args.piebench_root).expanduser().resolve(),
            tedbench_root=Path(args.tedbench_root).expanduser().resolve(),
            editbench_root=Path(args.editbench_root).expanduser().resolve(),
            python_bin=args.python.expanduser().resolve(),
            overwrite_data=args.overwrite_data,
        )
        datasets[dataset] = case_id_sequence(load_items(img_config))
    protocol_config = ProtocolConfig(
        version=args.protocol_version,
        split_seed=args.split_seed,
        calibration_fraction=args.calibration_fraction,
    )
    protocol = prepare_protocol(args.protocol_path.expanduser().resolve(), datasets, protocol_config)
    for dataset in datasets:
        entry = protocol["datasets"][dataset]
        print(
            f"[PROTOCOL] {dataset}: total={len(entry['all_ids'])} "
            f"calibration={len(entry['calibration_ids'])} evaluation={len(entry['evaluation_ids'])}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
