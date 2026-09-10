#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from dartcache.configs import load_allocation
from dartcache.core.protocol import (
    evaluation_limit as _evaluation_limit,
    load_protocol_dataset as _load_protocol_dataset,
)
from dartcache.methods.rf_inversion.config import (
    ARTIFACT_METADATA,
    DEN_TERMINAL_STEP,
    INV_TERMINAL_STEP,
    PROTOCOL_CONFIG,
    RETENTION_STEP,
    TRACE_ARTIFACT_METADATA,
)


ROOT = Path(__file__).resolve().parents[3]
METHOD_DIR = Path(__file__).resolve().parent
DEFAULT_PYTHON = Path(sys.executable)
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "three_bench"
DEFAULT_PIEBENCH_ROOT = ROOT / "data" / "PIEBench"
DEFAULT_TEDBENCH_ROOT = ROOT / "data" / "TEdBench"
DEFAULT_EDITBENCH_ROOT = ROOT / "data" / "EditBench"
DEFAULT_WEIGHTS = ROOT / "weights"
def evaluation_limit(total_limit: int) -> int:
    return _evaluation_limit(total_limit, PROTOCOL_CONFIG.calibration_fraction)


def load_protocol_dataset(protocol_path: str | Path, dataset: str) -> dict:
    return _load_protocol_dataset(protocol_path, dataset, expected_version=PROTOCOL_CONFIG.version)


def run(cmd: list[str], *, dry_run: bool = False) -> None:
    print("+ " + " ".join(cmd), flush=True)
    if dry_run:
        return
    env = os.environ.copy()
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce DARTCache on PIEBench, TEdBench, and EditBench. "
            "This is a single-allocation method pipeline, not an allocation sweep."
        )
    )
    parser.add_argument(
        "stage",
        choices=["protocol", "trace", "calibrate", "show-allocation", "static", "quality", "all"],
        help="Pipeline stage. 'all' runs the frozen protocol, trace, calibration, static, and quality stages.",
    )
    parser.add_argument("--datasets", default="all", help="Comma-separated subset: piebench,tedbench,editbench or all.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--piebench-root", type=Path, default=DEFAULT_PIEBENCH_ROOT)
    parser.add_argument("--tedbench-root", type=Path, default=DEFAULT_TEDBENCH_ROOT)
    parser.add_argument("--editbench-root", type=Path, default=DEFAULT_EDITBENCH_ROOT)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--total-budget", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--quality-methods", default="static")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite-data", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def dataset_names(text: str) -> list[str]:
    if text == "all":
        return ["piebench", "tedbench", "editbench"]
    return [item.strip().lower() for item in text.split(",") if item.strip()]


def method_names(text: str) -> list[str]:
    if text == "all":
        return ["static"]
    names = [item.strip().lower() for item in text.split(",") if item.strip()]
    invalid = [name for name in names if name != "static"]
    if invalid:
        raise SystemExit(f"Unknown quality methods: {invalid}")
    return names


def img_config_for(dataset: str, trace_root: Path) -> Path:
    if dataset == "piebench":
        return trace_root / "piebench_full" / "data" / "piebench_images.json"
    if dataset == "tedbench":
        return trace_root / "tedbench_full" / "data" / "val_100_fullmask_512" / "tedbench_images.json"
    if dataset == "editbench":
        return trace_root / "editbench_full" / "data" / "all_all_full_512" / "editbench_images.json"
    raise ValueError(f"Unknown dataset: {dataset}")


def evaluation_img_config_for(
    dataset: str,
    trace_root: Path,
    output_root: Path,
    protocol_path: Path,
    limit: int,
) -> Path:
    source = img_config_for(dataset, trace_root)
    limited_root = output_root / "_quality_configs" / dataset
    limited_root.mkdir(parents=True, exist_ok=True)
    limited_path = limited_root / (f"evaluation_limit{limit}.json" if limit > 0 else "evaluation.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    evaluation_ids = set(load_protocol_dataset(protocol_path, dataset)["evaluation_ids"])
    selected = []
    for index, item in enumerate(payload.get("imgs", [])):
        copied = dict(item)
        copied.setdefault("case_id", copied.get("global_index", index))
        copied.setdefault("global_index", index)
        if int(copied["case_id"]) in evaluation_ids:
            selected.append(copied)
    payload["imgs"] = selected
    if limit > 0:
        payload["imgs"] = payload["imgs"][: evaluation_limit(limit)]
    limited_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return limited_path


def main() -> None:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()
    trace_root = output_root / "full_traces"
    calibration_root = output_root / "calibration"
    run_root = output_root / "runs"
    quality_root = output_root / "quality"
    python = str(args.python.expanduser().resolve())
    protocol_path = output_root / "protocol.json"
    stages = (
        ["protocol", "trace", "calibrate", "show-allocation", "static", "quality"]
        if args.stage == "all"
        else [args.stage]
    )

    for stage in stages:
        if stage == "protocol":
            cmd = [
                python,
                str(ROOT / "dartcache" / "evaluation" / "trace.py"),
                "protocol",
                "--datasets",
                args.datasets,
                "--output-root",
                str(trace_root),
                "--protocol-path",
                str(protocol_path),
                "--piebench-root",
                str(args.piebench_root.expanduser().resolve()),
                "--tedbench-root",
                str(args.tedbench_root.expanduser().resolve()),
                "--editbench-root",
                str(args.editbench_root.expanduser().resolve()),
            ]
            if args.overwrite_data:
                cmd.append("--overwrite-data")
            run(cmd, dry_run=args.dry_run)

        elif stage == "trace":
            cmd = [
                python,
                str(ROOT / "dartcache" / "evaluation" / "trace.py"),
                "trace",
                "--datasets",
                args.datasets,
                "--output-root",
                str(trace_root),
                "--protocol-path",
                str(protocol_path),
                "--piebench-root",
                str(args.piebench_root.expanduser().resolve()),
                "--tedbench-root",
                str(args.tedbench_root.expanduser().resolve()),
                "--editbench-root",
                str(args.editbench_root.expanduser().resolve()),
                "--weights-dir",
                str(args.weights_dir.expanduser().resolve()),
                "--gpus",
                args.gpus,
                "--limit",
                str(args.limit),
            ]
            if args.overwrite:
                cmd.append("--overwrite")
            if args.resume:
                cmd.append("--resume")
            if args.overwrite_data:
                cmd.append("--overwrite-data")
            run(cmd, dry_run=args.dry_run)

        elif stage == "calibrate":
            for dataset in dataset_names(args.datasets):
                cmd = [
                    python,
                    str(ROOT / "dartcache" / "evaluation" / "calibrate.py"),
                    "--trace-root",
                    str(trace_root / f"{dataset}_full_trace"),
                    "--output-dir",
                    str(calibration_root / dataset),
                    "--protocol-path",
                    str(protocol_path),
                    "--dataset",
                    dataset,
                    "--total-budgets",
                    str(args.total_budget),
                    "--schedule-type",
                    "risk_quantile",
                    "--allocation-normalization",
                    "none",
                    "--aggregate",
                    "mean",
                    "--smooth-window",
                    "0",
                    "--inv-retention-step",
                    str(RETENTION_STEP["inversion"]),
                    "--denoise-retention-step",
                    str(RETENTION_STEP["denoising"]),
                    "--inv-terminal-step",
                    str(INV_TERMINAL_STEP),
                    "--den-terminal-step",
                    str(DEN_TERMINAL_STEP),
                    "--inv-anchor-terminal-step",
                    str(INV_TERMINAL_STEP),
                    "--den-anchor-terminal-step",
                    str(DEN_TERMINAL_STEP),
                    "--inv-force-terminal",
                    "--denoise-force-terminal",
                    "--limit",
                    str(args.limit),
                ]
                run(cmd, dry_run=args.dry_run)

        elif stage == "show-allocation":
            for dataset in dataset_names(args.datasets):
                calibration_dir = calibration_root / dataset
                if args.dry_run:
                    print(
                        f"+ show allocation {calibration_dir} "
                        f"--total-budget {args.total_budget}",
                        flush=True,
                    )
                    continue
                allocation = load_allocation(calibration_dir, args.total_budget)
                print(json.dumps(allocation, indent=2, ensure_ascii=False))

        elif stage == "static":
            runner = "run_static.py"
            cmd = [
                python,
                str(METHOD_DIR / runner),
                "--method",
                stage,
                "--datasets",
                args.datasets,
                "--output-root",
                str(run_root),
                "--trace-root-base",
                str(trace_root),
                "--calibration-root",
                str(calibration_root),
                "--protocol-path",
                str(protocol_path),
                "--weights-dir",
                str(args.weights_dir.expanduser().resolve()),
                "--gpus",
                args.gpus,
                "--total-budget",
                str(args.total_budget),
                "--limit",
                str(args.limit),
            ]
            if args.overwrite:
                cmd.append("--overwrite")
            run(cmd, dry_run=args.dry_run)

        elif stage == "quality":
            for dataset in dataset_names(args.datasets):
                img_config = (
                    img_config_for(dataset, trace_root)
                    if args.dry_run
                    else evaluation_img_config_for(dataset, trace_root, output_root, protocol_path, args.limit)
                )
                baseline = trace_root / f"{dataset}_full_trace" / "images"
                baseline_config_dir = trace_root / f"{dataset}_full_trace" / "configs" / "shards"
                for method in method_names(args.quality_methods):
                    candidate = run_root / dataset / f"{method}_b{args.total_budget:02d}" / "images"
                    candidate_config_dir = (
                        run_root / dataset / f"{method}_b{args.total_budget:02d}" / "configs" / "shards"
                    )
                    if not args.dry_run and not candidate.is_dir():
                        print(f"[QUALITY] skip missing candidate: {candidate}", flush=True)
                        continue
                    if not args.dry_run:
                        expected_ids = load_protocol_dataset(protocol_path, dataset)["evaluation_ids"]
                        if args.limit > 0:
                            expected_ids = expected_ids[: evaluation_limit(args.limit)]
                        for manifest_path, expected_metadata in (
                            (
                                trace_root / f"{dataset}_full_trace" / "manifest.json",
                                TRACE_ARTIFACT_METADATA,
                            ),
                            (
                                run_root / dataset / f"{method}_b{args.total_budget:02d}" / "manifest.json",
                                ARTIFACT_METADATA,
                            ),
                        ):
                            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                            mismatches = {
                                key: (manifest.get(key), expected)
                                for key, expected in expected_metadata.items()
                                if manifest.get(key) != expected
                            }
                            if mismatches:
                                raise RuntimeError(f"Stale quality input artifact {manifest_path}: {mismatches}")
                        candidate_manifest = json.loads(
                            (run_root / dataset / f"{method}_b{args.total_budget:02d}" / "manifest.json").read_text(
                                encoding="utf-8"
                            )
                        )
                        if candidate_manifest.get("evaluation_ids") != expected_ids:
                            raise RuntimeError(f"Candidate outputs do not match evaluation protocol: {candidate}")
                    output = quality_root / dataset / f"{method}_b{args.total_budget:02d}"
                    run(
                        [
                            python,
                            str(ROOT / "dartcache" / "evaluation" / "quality.py"),
                            "--img-config",
                            str(img_config),
                            "--protocol-path",
                            str(protocol_path),
                            "--dataset",
                            dataset,
                            "--baseline-dir",
                            str(baseline),
                            "--candidate-dir",
                            str(candidate),
                            "--baseline-config-dir",
                            str(baseline_config_dir),
                            "--candidate-config-dir",
                            str(candidate_config_dir),
                            "--output-dir",
                            str(output),
                            "--device",
                            "cuda",
                            "--batch-size",
                            "32",
                        ],
                        dry_run=args.dry_run,
                    )


if __name__ == "__main__":
    main()
