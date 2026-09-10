#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from dartcache.configs import load_allocation, parse_anchor_csv
from dartcache.core.protocol import evaluation_limit, load_protocol_dataset
from dartcache.methods.ot_rf.config import (
    ARTIFACT_METADATA,
    DEFAULT_ETA,
    DEFAULT_GAMMA,
    DEFAULT_NUM_STEPS,
    DEFAULT_OT_GUIDANCE_PHASE,
    DEFAULT_TRANSPORT_STRENGTH,
    DEN_TERMINAL_STEP,
    INV_TERMINAL_STEP,
    PROTOCOL_CONFIG,
    RETENTION_STEP,
    TRACE_ARTIFACT_METADATA,
    UPSTREAM_COMMIT,
)
from dartcache.methods.ot_rf.workflow import (
    dataset_names,
    image_config,
    parse_gpus,
    run_static,
    run_trace,
)
from dartcache.cache.prediction_cache import normalize_compute_steps


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PYTHON = Path(sys.executable)
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "ot_rf_three_bench"
DEFAULT_PIEBENCH_ROOT = ROOT / "data" / "PIEBench"
DEFAULT_TEDBENCH_ROOT = ROOT / "data" / "TEdBench"
DEFAULT_EDITBENCH_ROOT = ROOT / "data" / "EditBench"
DEFAULT_WEIGHTS = ROOT / "weights"


def run(command: list[str], *, dry_run: bool = False) -> None:
    print("+ " + " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, env=os.environ.copy(), check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run OT-RF with the DARTCache protocol, tracing, calibration, static "
            "cache, and quality-evaluation workflow."
        )
    )
    parser.add_argument(
        "stage",
        choices=[
            "protocol",
            "trace",
            "calibrate",
            "show-allocation",
            "static",
            "quality",
            "all",
            "run",
        ],
        help="'all' runs protocol, trace, calibration, static inference, and quality evaluation.",
    )
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--piebench-root", type=Path, default=DEFAULT_PIEBENCH_ROOT)
    parser.add_argument("--tedbench-root", type=Path, default=DEFAULT_TEDBENCH_ROOT)
    parser.add_argument("--editbench-root", type=Path, default=DEFAULT_EDITBENCH_ROOT)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--total-budget", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--quality-methods", default="static")
    parser.add_argument("--static-methods", default="static")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite-data", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument("--source-image", type=Path)
    parser.add_argument("--source-prompt", default="")
    parser.add_argument("--target-prompt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num-inversion-steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--num-inference-steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--eta", type=float, default=DEFAULT_ETA)
    parser.add_argument("--start-timestep", type=float, default=0.0)
    parser.add_argument("--stop-timestep", type=float, default=7 / 28)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--transport-strength", type=float, default=DEFAULT_TRANSPORT_STRENGTH)
    parser.add_argument("--ot-guidance-phase", type=float, default=DEFAULT_OT_GUIDANCE_PHASE)
    parser.add_argument("--use-ot-guidance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--respect-prompt-guidance", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dartcache-calibration-dir", type=Path)
    parser.add_argument("--dartcache-total-budget", type=int, default=20)
    parser.add_argument("--dartcache-schedule-type", default="risk_quantile")
    parser.add_argument("--inv-compute-steps")
    parser.add_argument("--denoise-compute-steps")
    return parser.parse_args()


def resolve_dartcache_schedules(args: argparse.Namespace):
    direct_requested = args.inv_compute_steps is not None or args.denoise_compute_steps is not None
    if args.dartcache_calibration_dir is not None and direct_requested:
        raise ValueError(
            "--dartcache-calibration-dir cannot be combined with explicit compute-step schedules."
        )
    if direct_requested:
        if args.inv_compute_steps is None or args.denoise_compute_steps is None:
            raise ValueError(
                "--inv-compute-steps and --denoise-compute-steps must be provided together."
            )
        inversion_steps = list(
            normalize_compute_steps(
                parse_anchor_csv(args.inv_compute_steps),
                args.num_inversion_steps,
                phase="inversion",
            )
        )
        denoising_steps = list(
            normalize_compute_steps(
                parse_anchor_csv(args.denoise_compute_steps),
                args.num_inference_steps,
                phase="denoising",
            )
        )
        return inversion_steps, denoising_steps, {
            "enabled": True,
            "source": "explicit",
            "inversion_compute_steps": inversion_steps,
            "denoising_compute_steps": denoising_steps,
        }
    if args.dartcache_calibration_dir is None:
        return None, None, {"enabled": False}

    calibration_dir = args.dartcache_calibration_dir.expanduser().resolve()
    allocation = load_allocation(
        calibration_dir,
        total_budget=args.dartcache_total_budget,
        schedule_type=args.dartcache_schedule_type,
        expected_metadata=ARTIFACT_METADATA,
    )
    inversion_steps = list(
        normalize_compute_steps(
            allocation["inv_anchors"],
            args.num_inversion_steps,
            phase="inversion",
        )
    )
    denoising_steps = list(
        normalize_compute_steps(
            allocation["den_anchors"],
            args.num_inference_steps,
            phase="denoising",
        )
    )
    return inversion_steps, denoising_steps, {
        "enabled": True,
        "source": "ot_rf_calibration",
        "calibration_dir": str(calibration_dir),
        "total_budget": allocation["total_budget"],
        "schedule_type": allocation["schedule_type"],
        "inversion_compute_steps": inversion_steps,
        "denoising_compute_steps": denoising_steps,
    }


def evaluation_img_config_for(
    dataset: str,
    trace_root: Path,
    output_root: Path,
    protocol_path: Path,
    limit: int,
) -> Path:
    payload = json.loads(image_config(dataset, trace_root).read_text(encoding="utf-8"))
    evaluation_ids = set(
        load_protocol_dataset(
            protocol_path,
            dataset,
            expected_version=PROTOCOL_CONFIG.version,
        )["evaluation_ids"]
    )
    selected = []
    for index, item in enumerate(payload["imgs"]):
        copied = dict(item)
        copied.setdefault("case_id", copied.get("global_index", index))
        copied.setdefault("global_index", index)
        if int(copied["case_id"]) in evaluation_ids:
            selected.append(copied)
    if limit > 0:
        selected = selected[: evaluation_limit(limit, PROTOCOL_CONFIG.calibration_fraction)]
    payload["imgs"] = selected
    path = output_root / "_quality_configs" / dataset / "evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def static_method_names(text: str) -> list[str]:
    allowed = {"static", "uniform_equal", "uniform_matched"}
    names = [item.strip().lower() for item in text.split(",") if item.strip()]
    invalid = [name for name in names if name not in allowed]
    if invalid or not names:
        raise ValueError(f"Unknown OT-RF static methods: {invalid or names}")
    return names


def run_single(args: argparse.Namespace) -> None:
    missing = [
        flag
        for flag, value in (
            ("--source-image", args.source_image),
            ("--target-prompt", args.target_prompt),
            ("--output", args.output),
        )
        if value is None
    ]
    if missing:
        raise SystemExit(f"OT-RF single-image run requires: {', '.join(missing)}")
    inversion_compute_steps, denoising_compute_steps, cache_config = resolve_dartcache_schedules(args)

    import numpy as np
    import torch
    from diffusers import FluxPipeline
    from PIL import Image

    from dartcache.methods.ot_rf.pipeline import OptimalTransportRFInversionPipeline

    dtype = getattr(torch, args.dtype)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    source_path = args.source_image.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    weights_path = args.weights_dir.expanduser().resolve()
    image = Image.open(source_path).convert("RGB").resize((args.width, args.height))
    started = time.time()
    base = FluxPipeline.from_pretrained(
        weights_path,
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    )
    pipe = OptimalTransportRFInversionPipeline.from_pipe(base).to(args.device)
    loaded = time.time()
    inverted_latents, image_latents, latent_image_ids = pipe.invert(
        image=image,
        source_prompt=args.source_prompt,
        num_inversion_steps=args.num_inversion_steps,
        gamma=args.gamma,
        height=args.height,
        width=args.width,
        compute_steps=inversion_compute_steps,
    )
    inverted = time.time()
    edited = pipe(
        prompt=args.target_prompt,
        inverted_latents=inverted_latents,
        image_latents=image_latents,
        latent_image_ids=latent_image_ids,
        start_timestep=args.start_timestep,
        stop_timestep=args.stop_timestep,
        num_inference_steps=args.num_inference_steps,
        eta=args.eta,
        guidance_scale=args.guidance_scale,
        use_ot_guidance=args.use_ot_guidance,
        transport_strength=args.transport_strength,
        ot_guidance_phase=args.ot_guidance_phase,
        respect_prompt_guidance=args.respect_prompt_guidance,
        height=args.height,
        width=args.width,
        compute_steps=denoising_compute_steps,
    ).images[0]
    finished = time.time()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    edited.save(output_path)
    metadata = {
        "method": "ot_rf",
        "upstream_commit": UPSTREAM_COMMIT,
        "source_image": str(source_path),
        "source_prompt": args.source_prompt,
        "target_prompt": args.target_prompt,
        "weights_dir": str(weights_path),
        "seed": args.seed,
        "dtype": args.dtype,
        "device": args.device,
        "height": args.height,
        "width": args.width,
        "num_inversion_steps": args.num_inversion_steps,
        "num_inference_steps": args.num_inference_steps,
        "gamma": args.gamma,
        "eta": args.eta,
        "start_timestep": args.start_timestep,
        "stop_timestep": args.stop_timestep,
        "guidance_scale": args.guidance_scale,
        "use_ot_guidance": args.use_ot_guidance,
        "transport_strength": args.transport_strength,
        "ot_guidance_phase": args.ot_guidance_phase,
        "respect_prompt_guidance": args.respect_prompt_guidance,
        "dartcache_cache": {**cache_config, "runtime": pipe.dartcache_cache_stats},
        "load_seconds": loaded - started,
        "inversion_seconds": inverted - loaded,
        "editing_seconds": finished - inverted,
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    metadata_path = output_path.with_suffix(output_path.suffix + ".json")
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OT-RF] image: {output_path}")
    print(f"[OT-RF] metadata: {metadata_path}")


def main() -> None:
    args = parse_args()
    if args.stage == "run":
        run_single(args)
        return

    output_root = args.output_root.expanduser().resolve()
    trace_root = output_root / "full_traces"
    calibration_root = output_root / "calibration"
    run_root = output_root / "runs"
    quality_root = output_root / "quality"
    protocol_path = output_root / "protocol.json"
    python = args.python.expanduser().resolve()
    weights_dir = args.weights_dir.expanduser().resolve()
    stages = (
        ["protocol", "trace", "calibrate", "show-allocation", "static", "quality"]
        if args.stage == "all"
        else [args.stage]
    )

    for stage in stages:
        if stage == "protocol":
            command = [
                str(python),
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
                "--protocol-version",
                PROTOCOL_CONFIG.version,
                "--split-seed",
                str(PROTOCOL_CONFIG.split_seed),
                "--calibration-fraction",
                str(PROTOCOL_CONFIG.calibration_fraction),
            ]
            if args.overwrite_data:
                command.append("--overwrite-data")
            run(command, dry_run=args.dry_run)
        elif stage == "trace":
            for dataset in dataset_names(args.datasets):
                if args.dry_run:
                    print(f"+ OT-RF trace dataset={dataset} output={trace_root}", flush=True)
                else:
                    run_trace(
                        dataset=dataset,
                        output_root=trace_root,
                        protocol_path=protocol_path,
                        weights_dir=weights_dir,
                        python=python,
                        gpus=parse_gpus(args.gpus),
                        limit=args.limit,
                        overwrite=args.overwrite,
                        resume=args.resume,
                    )
        elif stage == "calibrate":
            for dataset in dataset_names(args.datasets):
                command = [
                    str(python),
                    str(ROOT / "dartcache" / "evaluation" / "calibrate.py"),
                    "--host",
                    "ot_rf",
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
                run(command, dry_run=args.dry_run)
        elif stage == "show-allocation":
            for dataset in dataset_names(args.datasets):
                calibration_dir = calibration_root / dataset
                if args.dry_run:
                    print(f"+ show allocation {calibration_dir} --total-budget {args.total_budget}")
                else:
                    allocation = load_allocation(
                        calibration_dir,
                        args.total_budget,
                        expected_metadata=ARTIFACT_METADATA,
                    )
                    print(json.dumps(allocation, indent=2, ensure_ascii=False))
        elif stage == "static":
            for dataset in dataset_names(args.datasets):
                for method in static_method_names(args.static_methods):
                    if args.dry_run:
                        print(
                            f"+ OT-RF static dataset={dataset} method={method} "
                            f"budget={args.total_budget}",
                            flush=True,
                        )
                    else:
                        run_static(
                            dataset=dataset,
                            trace_root=trace_root,
                            calibration_root=calibration_root,
                            output_root=run_root,
                            protocol_path=protocol_path,
                            weights_dir=weights_dir,
                            python=python,
                            gpus=parse_gpus(args.gpus),
                            total_budget=args.total_budget,
                            method=method,
                            limit=args.limit,
                            overwrite=args.overwrite,
                            resume=args.resume,
                        )
        elif stage == "quality":
            for dataset in dataset_names(args.datasets):
                img_config = (
                    image_config(dataset, trace_root)
                    if args.dry_run
                    else evaluation_img_config_for(
                        dataset,
                        trace_root,
                        output_root,
                        protocol_path,
                        args.limit,
                    )
                )
                baseline_root = trace_root / f"{dataset}_full_trace"
                for method in static_method_names(args.quality_methods):
                    candidate_root = run_root / dataset / f"{method}_b{args.total_budget:02d}"
                    command = [
                        str(python),
                        str(ROOT / "dartcache" / "evaluation" / "quality.py"),
                        "--img-config",
                        str(img_config),
                        "--protocol-path",
                        str(protocol_path),
                        "--dataset",
                        dataset,
                        "--host",
                        "ot_rf",
                        "--baseline-dir",
                        str(baseline_root / "images"),
                        "--candidate-dir",
                        str(candidate_root / "images"),
                        "--baseline-config-dir",
                        str(baseline_root / "configs" / "shards"),
                        "--candidate-config-dir",
                        str(candidate_root / "configs" / "shards"),
                        "--output-dir",
                        str(quality_root / dataset / f"{method}_b{args.total_budget:02d}"),
                        "--device",
                        "cuda",
                        "--batch-size",
                        "32",
                    ]
                    if not args.dry_run:
                        for manifest_path, expected in (
                            (baseline_root / "manifest.json", TRACE_ARTIFACT_METADATA),
                            (candidate_root / "manifest.json", ARTIFACT_METADATA),
                        ):
                            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                            mismatches = {
                                key: (manifest.get(key), value)
                                for key, value in expected.items()
                                if manifest.get(key) != value
                            }
                            if mismatches:
                                raise RuntimeError(
                                    f"Incompatible OT-RF artifact {manifest_path}: {mismatches}"
                                )
                    run(command, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
