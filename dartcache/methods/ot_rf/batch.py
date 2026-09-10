#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers import FluxPipeline
from PIL import Image

from dartcache.configs import parse_anchor_csv

from dartcache.methods.ot_rf.config import (
    DEFAULT_ETA,
    DEFAULT_GAMMA,
    DEFAULT_NUM_STEPS,
    DEFAULT_OT_GUIDANCE_PHASE,
    DEFAULT_TRANSPORT_STRENGTH,
)
from dartcache.methods.ot_rf.pipeline import OptimalTransportRFInversionPipeline


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def resolve_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_trace(
    trace_root: Path,
    item: dict[str, Any],
    output_index: int,
    inversion_predictions: list[torch.Tensor],
    denoising_predictions: list[torch.Tensor],
    *,
    num_inversion_steps: int,
    num_inference_steps: int,
    seed: int,
) -> None:
    case_id = int(item["case_id"])
    case_dir = trace_root / "pred_tensors" / f"case_{case_id}"
    for phase, predictions in (
        ("inversion", inversion_predictions),
        ("denoise", denoising_predictions),
    ):
        phase_dir = case_dir / phase
        phase_dir.mkdir(parents=True, exist_ok=True)
        for step, prediction in enumerate(predictions):
            torch.save(prediction, phase_dir / f"pred_step_{step:02d}.pt")

    inversion_ice = []
    dt = 1.0 / num_inversion_steps
    for step in range(1, len(inversion_predictions)):
        delta = (
            inversion_predictions[step].float()
            - inversion_predictions[step - 1].float()
        )
        velocity_delta = float(delta.abs().mean())
        inversion_ice.append(
            {
                "step": step,
                "prev_step": step - 1,
                "timestep_ratio": step / num_inversion_steps,
                "dt": dt,
                "ice_l1_direct": dt * velocity_delta,
                "ice_l1_velocity_equiv": dt * velocity_delta,
                "velocity_delta_l1": velocity_delta,
                "prediction_type": "ot_rf_controlled_velocity",
            }
        )
    write_json(
        case_dir / "inv_ice_trace.json",
        {
            "case_id": case_id,
            "prediction_type": "ot_rf_controlled_velocity",
            "trace": inversion_ice,
        },
    )
    write_json(
        case_dir / "metadata.json",
        {
            "case_id": case_id,
            "output_index": output_index,
            "prompt": item["prompt"],
            "inversion_prompt": item.get("inversion_prompt", ""),
            "image": item["image"],
            "mask_image": item["mask_image"],
            "height": int(item.get("height", 512)),
            "width": int(item.get("width", 512)),
            "num_inversion_steps": num_inversion_steps,
            "num_inference_steps": num_inference_steps,
            "seed": seed,
            "inversion_signal": "controlled_velocity",
            "denoising_signal": "raw_noise_pred",
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one OT-RF dataset shard.")
    parser.add_argument("--img-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--trace-case-ids", type=Path)
    parser.add_argument("--inv-compute-steps")
    parser.add_argument("--denoise-compute-steps")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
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
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.inv_compute_steps is None) != (args.denoise_compute_steps is None):
        raise ValueError("Both compute-step schedules must be provided together.")
    inversion_compute_steps = (
        None if args.inv_compute_steps is None else parse_anchor_csv(args.inv_compute_steps)
    )
    denoising_compute_steps = (
        None if args.denoise_compute_steps is None else parse_anchor_csv(args.denoise_compute_steps)
    )
    trace_ids = (
        set()
        if args.trace_case_ids is None
        else {int(case_id) for case_id in read_json(args.trace_case_ids)}
    )
    if trace_ids and args.trace_root is None:
        raise ValueError("--trace-root is required when --trace-case-ids is provided.")

    items = read_json(args.img_config)["imgs"]
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for output_index, item in enumerate(items, start=1):
        case_id = int(item.get("case_id", item.get("global_index", output_index - 1)))
        output_path = output_dir / f"{output_index:03d}.png"
        case_trace_dir = (
            None
            if args.trace_root is None
            else args.trace_root.expanduser().resolve() / "pred_tensors" / f"case_{case_id}"
        )
        trace_complete = (
            case_id not in trace_ids
            or (
                case_trace_dir is not None
                and (case_trace_dir / "metadata.json").is_file()
                and all(
                    (case_trace_dir / phase / f"pred_step_{step:02d}.pt").is_file()
                    for phase, num_steps in (
                        ("inversion", args.num_inversion_steps),
                        ("denoise", args.num_inference_steps),
                    )
                    for step in range(num_steps)
                )
            )
        )
        if args.resume and output_path.is_file() and trace_complete:
            print(f"[OT-RF] skip complete case={case_id}", flush=True)
        else:
            pending.append((output_index, {**item, "case_id": case_id}))
    if not pending:
        return

    dtype = getattr(torch, args.dtype)
    base = FluxPipeline.from_pretrained(
        args.weights_dir.expanduser().resolve(),
        torch_dtype=dtype,
        local_files_only=args.local_files_only,
    )
    pipe = OptimalTransportRFInversionPipeline.from_pipe(base).to(args.device)
    timing_rows = []

    for output_index, item in pending:
        case_id = int(item["case_id"])
        output_path = output_dir / f"{output_index:03d}.png"
        trace_case = case_id in trace_ids

        seed_everything(args.seed)
        image = Image.open(resolve_path(item["image"])).convert("RGB")
        width = int(item.get("width", image.width))
        height = int(item.get("height", image.height))
        image = image.resize((width, height))
        inversion_predictions: list[torch.Tensor] = []
        denoising_predictions: list[torch.Tensor] = []

        started = time.time()
        inverted_latents, image_latents, latent_image_ids = pipe.invert(
            image=image,
            source_prompt=item.get("inversion_prompt", ""),
            num_inversion_steps=args.num_inversion_steps,
            gamma=args.gamma,
            height=height,
            width=width,
            compute_steps=inversion_compute_steps,
            prediction_callback=(
                lambda _, prediction: inversion_predictions.append(
                    prediction.detach().float().cpu()
                )
                if trace_case
                else None
            ),
        )
        inverted = time.time()
        edited = pipe(
            prompt=item["prompt"],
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
            height=height,
            width=width,
            compute_steps=denoising_compute_steps,
            prediction_callback=(
                lambda _, prediction: denoising_predictions.append(
                    prediction.detach().float().cpu()
                )
                if trace_case
                else None
            ),
        ).images[0]
        finished = time.time()
        edited.save(output_path)

        if trace_case:
            save_trace(
                args.trace_root.expanduser().resolve(),
                item,
                output_index,
                inversion_predictions,
                denoising_predictions,
                num_inversion_steps=args.num_inversion_steps,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed,
            )
        timing_rows.append(
            {
                "case_id": case_id,
                "output_index": output_index,
                "inversion_seconds": inverted - started,
                "editing_seconds": finished - inverted,
                "cache": pipe.dartcache_cache_stats,
            }
        )
        print(
            f"[OT-RF] case={case_id} index={output_index}/{len(items)} "
            f"inv_calls={pipe.dartcache_cache_stats['inversion']['transformer_calls']} "
            f"den_calls={pipe.dartcache_cache_stats['denoising']['transformer_calls']}",
            flush=True,
        )

    timing_path = output_dir.parent / f"{output_dir.name}_timings.json"
    if args.resume and timing_path.is_file():
        existing_rows = read_json(timing_path)
        by_case = {int(row["case_id"]): row for row in existing_rows}
        by_case.update({int(row["case_id"]): row for row in timing_rows})
        timing_rows = [by_case[case_id] for case_id in sorted(by_case)]
    write_json(timing_path, timing_rows)


if __name__ == "__main__":
    main()
