from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from dartcache.configs import load_allocation, parse_anchor_csv
from dartcache.core.protocol import evaluation_limit, filter_items_by_case_ids, load_protocol_dataset
from dartcache.methods.ot_rf.config import (
    ARTIFACT_METADATA,
    DEFAULT_ETA,
    DEFAULT_GAMMA,
    DEFAULT_NUM_STEPS,
    DEFAULT_OT_GUIDANCE_PHASE,
    DEFAULT_TRANSPORT_STRENGTH,
    PROTOCOL_CONFIG,
    TRACE_ARTIFACT_METADATA,
    UPSTREAM_COMMIT,
)


DATASETS = {
    "piebench": ("piebench_full/data/piebench_images.json", "piebench"),
    "tedbench": ("tedbench_full/data/val_100_fullmask_512/tedbench_images.json", "tedbench"),
    "editbench": ("editbench_full/data/all_all_full_512/editbench_images.json", "editbench"),
}


def now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dataset_names(text: str) -> list[str]:
    if text == "all":
        return list(DATASETS)
    names = [item.strip().lower() for item in text.split(",") if item.strip()]
    invalid = [name for name in names if name not in DATASETS]
    if invalid:
        raise ValueError(f"Unknown datasets: {invalid}")
    return names


def parse_gpus(text: str) -> list[int]:
    gpus = [int(item) for item in text.split(",") if item.strip()]
    if not gpus:
        raise ValueError("At least one GPU is required.")
    return gpus


def split_shards(items: list[dict[str, Any]], count: int) -> list[list[dict[str, Any]]]:
    return [items[index::count] for index in range(count)]


def validate_metadata(path: Path, expected: dict[str, Any]) -> None:
    if not path.is_file():
        raise RuntimeError(f"Missing artifact manifest: {path}")
    payload = read_json(path)
    mismatches = {
        key: (payload.get(key), value)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Incompatible artifact metadata in {path}: {mismatches}")


def validate_shard_images(root: Path, shards: list[list[dict[str, Any]]]) -> None:
    for shard_id, items in enumerate(shards):
        image_dir = root / "images" / f"shard{shard_id}"
        actual = len(list(image_dir.glob("*.png"))) if image_dir.is_dir() else 0
        if actual != len(items):
            raise RuntimeError(
                f"OT-RF shard {shard_id} is incomplete: expected={len(items)} images, actual={actual}"
            )


def image_config(dataset: str, trace_root: Path) -> Path:
    relative, _ = DATASETS[dataset]
    return trace_root / relative


def load_items(path: Path) -> list[dict[str, Any]]:
    items = []
    for index, item in enumerate(read_json(path)["imgs"]):
        copied = dict(item)
        copied.setdefault("case_id", copied.get("global_index", index))
        copied.setdefault("global_index", index)
        items.append(copied)
    return items


def load_fixed_allocation(
    calibration_dir: Path,
    *,
    total_budget: int,
    inversion_budget: int,
    denoising_budget: int,
    schedule_type: str,
) -> dict[str, Any]:
    if inversion_budget + denoising_budget != total_budget:
        raise ValueError("Fixed stage budgets must sum to the total budget.")
    validate_metadata(calibration_dir / "metadata.json", ARTIFACT_METADATA)
    with (calibration_dir / "stage_budget_risk.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))
    selected = {}
    for phase, budget in (
        ("inversion", inversion_budget),
        ("denoising", denoising_budget),
    ):
        matches = [
            row
            for row in rows
            if row["phase"] == phase
            and int(row["budget"]) == budget
            and row["schedule_type"] == schedule_type
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one {phase} B{budget} {schedule_type} schedule in "
                f"{calibration_dir / 'stage_budget_risk.csv'}, found {len(matches)}."
            )
        selected[phase] = matches[0]
    return {
        "total_budget": total_budget,
        "inv_budget": inversion_budget,
        "den_budget": denoising_budget,
        "schedule_type": schedule_type,
        "inv_anchors": parse_anchor_csv(selected["inversion"]["anchors"]),
        "den_anchors": parse_anchor_csv(selected["denoising"]["anchors"]),
        "inv_terminal_step": int(selected["inversion"]["anchors"].split(",")[-1]),
        "den_terminal_step": int(selected["denoising"]["anchors"].split(",")[-1]),
        "phi_inv": float(selected["inversion"]["phi_sq_interval_mass"]),
        "phi_den": float(selected["denoising"]["phi_sq_interval_mass"]),
    }


def _run_worker(
    *,
    python: Path,
    gpu: int,
    shard_id: int,
    shard_path: Path,
    output_dir: Path,
    weights_dir: Path,
    log_dir: Path,
    trace_root: Path | None = None,
    trace_case_ids: Path | None = None,
    inversion_steps: list[int] | None = None,
    denoising_steps: list[int] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    command = [
        str(python),
        "-m",
        "dartcache.methods.ot_rf.batch",
        "--img-config",
        str(shard_path),
        "--output-dir",
        str(output_dir),
        "--weights-dir",
        str(weights_dir),
    ]
    if trace_root is not None and trace_case_ids is not None:
        command.extend(["--trace-root", str(trace_root), "--trace-case-ids", str(trace_case_ids)])
    if inversion_steps is not None and denoising_steps is not None:
        command.extend(
            [
                "--inv-compute-steps",
                ",".join(str(step) for step in inversion_steps),
                "--denoise-compute-steps",
                ",".join(str(step) for step in denoising_steps),
            ]
        )
    if resume:
        command.append("--resume")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    log_path = log_dir / f"shard{shard_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("a" if resume else "w", encoding="utf-8") as log:
        log.write(f"start_iso={now_iso()}\n")
        log.write("command=" + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(
            command,
            cwd=Path(__file__).resolve().parents[3],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    images = len(list(output_dir.glob("*.png")))
    elapsed = time.time() - started
    return {
        "shard": shard_id,
        "gpu": gpu,
        "returncode": result.returncode,
        "num_images": images,
        "elapsed_seconds": elapsed,
        "seconds_per_image": elapsed / images if images else None,
        "log": str(log_path),
    }


def _run_shards(
    *,
    python: Path,
    gpus: list[int],
    shards: list[list[dict[str, Any]]],
    root: Path,
    weights_dir: Path,
    prefix: str,
    trace_root: Path | None = None,
    trace_case_ids: Path | None = None,
    inversion_steps: list[int] | None = None,
    denoising_steps: list[int] | None = None,
    resume: bool = False,
) -> list[dict[str, Any]]:
    futures = {}
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for shard_id, (gpu, items) in enumerate(zip(gpus, shards)):
            shard_path = root / "configs" / "shards" / f"{prefix}_shard{shard_id}.json"
            write_json(shard_path, {"imgs": items})
            if not items:
                continue
            future = pool.submit(
                _run_worker,
                python=python,
                gpu=gpu,
                shard_id=shard_id,
                shard_path=shard_path,
                output_dir=root / "images" / f"shard{shard_id}",
                weights_dir=weights_dir,
                log_dir=root / "logs",
                trace_root=trace_root,
                trace_case_ids=trace_case_ids,
                inversion_steps=inversion_steps,
                denoising_steps=denoising_steps,
                resume=resume,
            )
            futures[future] = shard_id
        rows = [future.result() for future in as_completed(futures)]
    rows.sort(key=lambda row: int(row["shard"]))
    write_csv(root / "run_shards.csv", rows)
    failed = [row for row in rows if row["returncode"]]
    if failed:
        raise RuntimeError(f"OT-RF shard failures: {failed}")
    return rows


def run_trace(
    *,
    dataset: str,
    output_root: Path,
    protocol_path: Path,
    weights_dir: Path,
    python: Path,
    gpus: list[int],
    limit: int,
    overwrite: bool,
    resume: bool,
) -> Path:
    protocol = load_protocol_dataset(
        protocol_path,
        dataset,
        expected_version=PROTOCOL_CONFIG.version,
    )
    all_items = load_items(image_config(dataset, output_root))
    selected_ids = list(protocol["all_ids"])
    calibration_ids = list(protocol["calibration_ids"])
    evaluation_ids = list(protocol["evaluation_ids"])
    if limit > 0:
        calibration_ids = calibration_ids[:limit]
        evaluation_ids = evaluation_ids[:evaluation_limit(limit, PROTOCOL_CONFIG.calibration_fraction)]
        selected_ids = calibration_ids + evaluation_ids
    items = filter_items_by_case_ids(all_items, selected_ids)
    trace_dir = output_root / f"{dataset}_full_trace"
    manifest_identity = {
        **TRACE_ARTIFACT_METADATA,
        "dataset": dataset,
        "protocol_path": str(protocol_path),
        "calibration_ids": calibration_ids,
        "evaluation_ids": evaluation_ids,
        "weights_dir": str(weights_dir),
        "num_inversion_steps": DEFAULT_NUM_STEPS,
        "num_inference_steps": DEFAULT_NUM_STEPS,
        "upstream_commit": UPSTREAM_COMMIT,
    }
    if trace_dir.exists() and overwrite:
        shutil.rmtree(trace_dir)
    elif trace_dir.exists() and not resume:
        raise RuntimeError(f"Trace output exists; pass --overwrite or --resume: {trace_dir}")
    elif trace_dir.exists():
        validate_metadata(trace_dir / "manifest.json", manifest_identity)
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_ids_path = trace_dir / "calibration_cases.json"
    write_json(trace_ids_path, calibration_ids)
    write_json(trace_dir / "evaluation_cases.json", evaluation_ids)
    write_json(
        trace_dir / "manifest.json",
        {
            "created_at": now_iso(),
            "purpose": "OT-RF full-reference images and prediction traces",
            **manifest_identity,
            "img_config": str(image_config(dataset, output_root)),
            "num_cases": len(items),
            "gpus": gpus,
            "seed": 42,
            "trace_semantics": (
                "all selected cases save Full OT-RF images; calibration cases dump "
                "controlled inversion velocity and raw editing noise predictions"
            ),
        },
    )
    shards = split_shards(items, len(gpus))
    _run_shards(
        python=python,
        gpus=gpus,
        shards=shards,
        root=trace_dir,
        weights_dir=weights_dir,
        prefix=DATASETS[dataset][1],
        trace_root=trace_dir,
        trace_case_ids=trace_ids_path,
        resume=resume,
    )
    validate_shard_images(trace_dir, shards)
    missing_traces = [
        case_id
        for case_id in calibration_ids
        if not all(
            (
                trace_dir
                / "pred_tensors"
                / f"case_{case_id}"
                / phase
                / f"pred_step_{step:02d}.pt"
            ).is_file()
            for phase in ("inversion", "denoise")
            for step in range(DEFAULT_NUM_STEPS)
        )
    ]
    if missing_traces:
        raise RuntimeError(f"Incomplete OT-RF prediction traces: {missing_traces[:20]}")
    write_json(
        trace_dir / "trace_validation.json",
        {
            "complete": True,
            "num_reference_cases": len(items),
            "num_trace_cases": len(calibration_ids),
            "required_steps": {
                "inversion": list(range(DEFAULT_NUM_STEPS)),
                "denoise": list(range(DEFAULT_NUM_STEPS)),
            },
        },
    )
    return trace_dir


def run_static(
    *,
    dataset: str,
    trace_root: Path,
    calibration_root: Path,
    output_root: Path,
    protocol_path: Path,
    weights_dir: Path,
    python: Path,
    gpus: list[int],
    total_budget: int,
    method: str,
    limit: int,
    overwrite: bool,
    resume: bool,
) -> Path:
    protocol = load_protocol_dataset(
        protocol_path,
        dataset,
        expected_version=PROTOCOL_CONFIG.version,
    )
    items = filter_items_by_case_ids(
        load_items(image_config(dataset, trace_root)),
        protocol["evaluation_ids"],
        evaluation_limit(limit, PROTOCOL_CONFIG.calibration_fraction) if limit > 0 else 0,
    )
    calibration_dir = calibration_root / dataset
    if method == "static":
        allocation = load_allocation(
            calibration_dir,
            total_budget=total_budget,
            expected_metadata=ARTIFACT_METADATA,
        )
    elif method == "uniform_equal":
        if total_budget % 2:
            raise ValueError("uniform_equal requires an even total budget.")
        allocation = load_fixed_allocation(
            calibration_dir,
            total_budget=total_budget,
            inversion_budget=total_budget // 2,
            denoising_budget=total_budget // 2,
            schedule_type="uniform",
        )
    elif method == "uniform_matched":
        matched = load_allocation(
            calibration_dir,
            total_budget=total_budget,
            expected_metadata=ARTIFACT_METADATA,
        )
        allocation = load_fixed_allocation(
            calibration_dir,
            total_budget=total_budget,
            inversion_budget=int(matched["inv_budget"]),
            denoising_budget=int(matched["den_budget"]),
            schedule_type="uniform",
        )
    else:
        raise ValueError(f"Unknown OT-RF static method: {method}")
    run_root = output_root / dataset / f"{method}_b{total_budget:02d}"
    evaluation_ids = [int(item["case_id"]) for item in items]
    manifest_identity = {
        **ARTIFACT_METADATA,
        "dataset": dataset,
        "method": method,
        "protocol_path": str(protocol_path),
        "evaluation_ids": evaluation_ids,
        "calibration_dir": str(calibration_root / dataset),
        "allocation": allocation,
        "total_budget": total_budget,
        "weights_dir": str(weights_dir),
        "upstream_commit": UPSTREAM_COMMIT,
    }
    if run_root.exists() and overwrite:
        shutil.rmtree(run_root)
    elif run_root.exists() and not resume:
        raise RuntimeError(f"Static output exists; pass --overwrite or --resume: {run_root}")
    elif run_root.exists():
        validate_metadata(run_root / "manifest.json", manifest_identity)
    run_root.mkdir(parents=True, exist_ok=True)
    write_json(
        run_root / "manifest.json",
        {
            "created_at": now_iso(),
            **manifest_identity,
            "num_inversion_steps": DEFAULT_NUM_STEPS,
            "num_inference_steps": DEFAULT_NUM_STEPS,
            "gamma": DEFAULT_GAMMA,
            "eta": DEFAULT_ETA,
            "transport_strength": DEFAULT_TRANSPORT_STRENGTH,
            "ot_guidance_phase": DEFAULT_OT_GUIDANCE_PHASE,
        },
    )
    shards = split_shards(items, len(gpus))
    _run_shards(
        python=python,
        gpus=gpus,
        shards=shards,
        root=run_root,
        weights_dir=weights_dir,
        prefix=DATASETS[dataset][1],
        inversion_steps=allocation["inv_anchors"],
        denoising_steps=allocation["den_anchors"],
        resume=resume,
    )
    validate_shard_images(run_root, shards)
    return run_root
