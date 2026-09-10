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


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dartcache.configs import build_dartcache_config, load_allocation, write_json  # noqa: E402
from dartcache.core.protocol import (  # noqa: E402
    evaluation_limit,
    filter_items_by_case_ids,
    load_protocol_dataset,
)
from dartcache.methods.rf_inversion.config import ARTIFACT_METADATA, PROTOCOL_CONFIG  # noqa: E402


DEFAULT_PYTHON = Path(sys.executable)
DEFAULT_WEIGHTS = ROOT / "weights"
DEFAULT_BASE_CONFIG = ROOT / "configs" / "prompt-guided" / "cache_configs.json"
DEFAULT_TRACE_ROOT_BASE = ROOT / "outputs" / "full_traces"
DEFAULT_CALIBRATION_ROOT = ROOT / "outputs" / "calibration"
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "dartcache_runs"

DATASETS = {
    "piebench": {
        "img_config": DEFAULT_TRACE_ROOT_BASE / "piebench_full" / "data" / "piebench_images.json",
        "trace_dir": "piebench_full_trace",
        "prepared_dir": "piebench_full",
        "shard_prefix": "piebench",
    },
    "tedbench": {
        "img_config": DEFAULT_TRACE_ROOT_BASE / "tedbench_full" / "data" / "val_100_fullmask_512" / "tedbench_images.json",
        "trace_dir": "tedbench_full_trace",
        "prepared_dir": "tedbench_full",
        "shard_prefix": "tedbench",
    },
    "editbench": {
        "img_config": DEFAULT_TRACE_ROOT_BASE / "editbench_full" / "data" / "all_all_full_512" / "editbench_images.json",
        "trace_dir": "editbench_full_trace",
        "prepared_dir": "editbench_full",
        "shard_prefix": "editbench",
    },
}


def now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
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


def dataset_img_config(dataset: str, trace_root_base: Path) -> Path:
    spec = DATASETS[dataset]
    if spec["prepared_dir"] is None:
        return Path(spec["img_config"])
    return trace_root_base / str(spec["prepared_dir"]) / Path(spec["img_config"]).relative_to(DEFAULT_TRACE_ROOT_BASE / str(spec["prepared_dir"]))


def load_items(path: Path, limit: int, evaluation_ids: list[int] | None = None) -> list[dict[str, Any]]:
    items = []
    for index, item in enumerate(load_json(path)["imgs"]):
        copied = dict(item)
        copied.setdefault("case_id", index)
        copied.setdefault("global_index", index)
        items.append(copied)
    if evaluation_ids is not None:
        return filter_items_by_case_ids(items, evaluation_ids, limit)
    return items[:limit] if limit > 0 else items


def flatten_shards(run_root: Path) -> int:
    flat_dir = run_root / "images"
    if flat_dir.exists():
        shutil.rmtree(flat_dir)
    flat_dir.mkdir(parents=True, exist_ok=True)
    counter = 1
    shard_dirs = sorted(run_root.glob("shards/shard*"), key=lambda path: int(path.name.replace("shard", "")))
    for shard_dir in shard_dirs:
        images = sorted(shard_dir.glob("*.png"), key=lambda path: int(path.stem) if path.stem.isdigit() else path.name)
        for image_path in images:
            shutil.copy2(image_path, flat_dir / f"{counter:03d}.png")
            counter += 1
    return counter - 1


def run_shard(
    *,
    python: Path,
    dataset: str,
    method: str,
    run_root: Path,
    shard_id: int,
    gpu: int,
    weights_dir: Path,
    config_path: Path,
    img_config_path: Path,
) -> dict[str, Any]:
    out_dir = run_root / "shards" / f"shard{shard_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_root / "logs" / f"{method}_shard{shard_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(python),
        str(ROOT / "dartcache" / "methods" / "rf_inversion" / "backend" / "inpaint.py"),
        "--weights_dir",
        str(weights_dir),
        "--config_path",
        str(config_path),
        "--img_config",
        str(img_config_path),
        "--output_dir",
        str(out_dir),
        "--use_predefine",
        "1",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    start = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"start_iso={now_iso()}\n")
        log.write(f"dataset={dataset}\n")
        log.write(f"method={method}\n")
        log.write(f"gpu={gpu}\n")
        log.write("cmd=" + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.time() - start
    images = len(list(out_dir.glob("*.png")))
    return {
        "dataset": dataset,
        "method": method,
        "shard": shard_id,
        "gpu": gpu,
        "elapsed_sec": f"{elapsed:.6f}",
        "num_images": images,
        "sec_per_image": f"{elapsed / images:.6f}" if images else "nan",
        "returncode": proc.returncode,
        "log_file": str(log_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one DARTCache allocation on PIEBench, TEdBench, and EditBench.")
    parser.add_argument("--method", choices=["static"], required=True)
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--trace-root-base", type=Path, default=DEFAULT_TRACE_ROOT_BASE)
    parser.add_argument("--calibration-root", type=Path, default=DEFAULT_CALIBRATION_ROOT)
    parser.add_argument("--protocol-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--total-budget", type=int, default=20)
    parser.add_argument("--schedule-type", default="risk_quantile")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trace_root_base = args.trace_root_base.expanduser().resolve()
    calibration_root = args.calibration_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    protocol_path = args.protocol_path.expanduser().resolve()
    gpus = parse_ints(args.gpus)
    if not gpus:
        raise SystemExit("At least one GPU is required.")

    for dataset in dataset_names(args.datasets):
        protocol_entry = load_protocol_dataset(
            protocol_path,
            dataset,
            expected_version=PROTOCOL_CONFIG.version,
        )
        img_config = dataset_img_config(dataset, trace_root_base)
        if not img_config.is_file():
            raise SystemExit(f"Missing image config for {dataset}: {img_config}")
        calibration_dir = calibration_root / dataset
        calibration_metadata = load_json(calibration_dir / "metadata.json")
        expected_calibration_ids = protocol_entry["calibration_ids"]
        if args.limit > 0:
            expected_calibration_ids = expected_calibration_ids[: max(1, math.ceil(0.10 * args.limit))]
        if calibration_metadata.get("protocol_path") != str(protocol_path):
            raise RuntimeError(f"Calibration protocol does not match static protocol: {calibration_dir}")
        if calibration_metadata.get("calibration_ids") != expected_calibration_ids:
            raise RuntimeError(f"Calibration IDs do not match protocol: {calibration_dir}")
        allocation = load_allocation(calibration_dir, total_budget=args.total_budget, schedule_type=args.schedule_type)
        items = load_items(
            img_config,
            evaluation_limit(args.limit, PROTOCOL_CONFIG.calibration_fraction),
            protocol_entry["evaluation_ids"],
        )
        actual_evaluation_ids = [int(item["case_id"]) for item in items]
        run_root = output_root / dataset / f"{args.method}_b{args.total_budget:02d}"
        if run_root.exists() and args.overwrite:
            shutil.rmtree(run_root)
        if (run_root / "images").is_dir() and not args.overwrite:
            manifest_path = run_root / "manifest.json"
            manifest = load_json(manifest_path) if manifest_path.is_file() else {}
            expected_ids = actual_evaluation_ids
            if any(manifest.get(key) != value for key, value in ARTIFACT_METADATA.items()):
                raise RuntimeError(f"Stale static output metadata: {manifest_path}")
            if manifest.get("evaluation_ids") != expected_ids:
                raise RuntimeError(f"Static output evaluation IDs differ from protocol: {manifest_path}")
            print(f"[RUN] skip validated existing dataset={dataset} method={args.method} root={run_root}", flush=True)
            continue
        run_root.mkdir(parents=True, exist_ok=True)

        config = build_dartcache_config(
            base_config=args.base_config,
            calibration_dir=calibration_dir,
            method=args.method,
            total_budget=args.total_budget,
            schedule_type=args.schedule_type,
        )
        config_path = run_root / "config.json"
        write_json(config_path, config)
        write_json(
            run_root / "manifest.json",
            {
                "created_at": now_iso(),
                "dataset": dataset,
                "method": args.method,
                **ARTIFACT_METADATA,
                "protocol_path": str(protocol_path),
                "evaluation_ids": actual_evaluation_ids,
                "img_config": str(img_config),
                "calibration_dir": str(calibration_dir),
                "allocation": allocation,
                "total_budget": args.total_budget,
                "schedule_type": args.schedule_type,
                "gpus": gpus,
            },
        )

        shards = split_shards(items, len(gpus))
        shard_config_dir = run_root / "configs" / "shards"
        shard_config_dir.mkdir(parents=True, exist_ok=True)
        shard_paths = []
        for shard_id, shard_items in enumerate(shards):
            path = shard_config_dir / f"{DATASETS[dataset]['shard_prefix']}_shard{shard_id}.json"
            write_json(path, {"imgs": shard_items})
            shard_paths.append(path)

        print(
            f"[RUN] dataset={dataset} method={args.method} n={len(items)} "
            f"inv={allocation['inv_anchors']} den={allocation['den_anchors']} root={run_root}",
            flush=True,
        )
        rows = []
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = {
                pool.submit(
                    run_shard,
                    python=args.python.expanduser().resolve(),
                    dataset=dataset,
                    method=args.method,
                    run_root=run_root,
                    shard_id=shard_id,
                    gpu=gpu,
                    weights_dir=args.weights_dir.expanduser().resolve(),
                    config_path=config_path,
                    img_config_path=shard_paths[shard_id],
                ): shard_id
                for shard_id, gpu in enumerate(gpus)
                if shards[shard_id]
            }
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                print(
                    f"[RUN] dataset={dataset} method={args.method} shard={row['shard']} "
                    f"gpu={row['gpu']} images={row['num_images']} rc={row['returncode']}",
                    flush=True,
                )
        rows.sort(key=lambda row: int(row["shard"]))
        write_csv(run_root / "run_shards.csv", rows)
        bad = [row for row in rows if int(row["returncode"]) != 0]
        if bad:
            raise SystemExit(f"Run failed for dataset={dataset}, method={args.method}: {bad}")
        count = flatten_shards(run_root)
        if count != len(items):
            raise SystemExit(f"Expected {len(items)} images but found {count}: {run_root}")
        print(f"[RUN] complete dataset={dataset} method={args.method} images={count}", flush=True)


if __name__ == "__main__":
    main()
