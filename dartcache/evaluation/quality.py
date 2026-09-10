#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import lpips
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dartcache.evaluation.datasets import ordered_case_paths  # noqa: E402
from dartcache.core.protocol import filter_items_by_case_ids, load_protocol_dataset  # noqa: E402
from dartcache.methods.ot_rf.config import PROTOCOL_CONFIG as OT_RF_PROTOCOL_CONFIG  # noqa: E402
from dartcache.methods.rf_inversion.config import PROTOCOL_CONFIG as RF_PROTOCOL_CONFIG  # noqa: E402


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path


def summarize(values: list[float]) -> dict[str, float]:
    values = [float(value) for value in values if math.isfinite(float(value))]
    if not values:
        return {"n": 0, "mean": float("nan"), "std": float("nan")}
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def psnr_from_mse(mse: float) -> float:
    return float("inf") if mse <= 0 else float(10.0 * math.log10(1.0 / mse))


def load_rgb(path: Path, size: tuple[int, int] | None = None) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.BICUBIC)
    return image


def load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    mask = Image.open(path).convert("L").resize(size, Image.Resampling.NEAREST)
    return (np.asarray(mask, dtype=np.float64) > 0.0).astype(np.float64)


def image_tensor(image: Image.Image) -> torch.Tensor:
    return transforms.ToTensor()(image).mul(2.0).sub(1.0)


def masked_lpips_image(base: np.ndarray, cand: np.ndarray, mask: np.ndarray, region: str) -> tuple[Image.Image, Image.Image]:
    if region == "mask":
        weight = mask[..., None]
    elif region == "background":
        weight = (1.0 - mask)[..., None]
    elif region == "all":
        weight = np.ones((*mask.shape, 1), dtype=np.float64)
    else:
        raise ValueError(f"Unknown region: {region}")
    neutral = np.full_like(base, 0.5)
    base_comp = base * weight + neutral * (1.0 - weight)
    cand_comp = cand * weight + neutral * (1.0 - weight)
    base_img = Image.fromarray(np.clip(base_comp * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    cand_img = Image.fromarray(np.clip(cand_comp * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    return base_img, cand_img


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Region-aware PSNR/LPIPS against full inference outputs.")
    parser.add_argument("--img-config", type=Path, default=ROOT / "configs" / "prompt-guided" / "prompt_images.json")
    parser.add_argument("--protocol-path", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--host", choices=["rf_inversion", "ot_rf"], default="rf_inversion")
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--baseline-config-dir", type=Path)
    parser.add_argument("--candidate-config-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    protocol_config = {
        "rf_inversion": RF_PROTOCOL_CONFIG,
        "ot_rf": OT_RF_PROTOCOL_CONFIG,
    }[args.host]
    evaluation_ids = load_protocol_dataset(
        args.protocol_path,
        args.dataset,
        expected_version=protocol_config.version,
    )["evaluation_ids"]
    items = filter_items_by_case_ids(load_json(args.img_config)["imgs"], evaluation_ids)
    baseline_paths, baseline_case_mapped = ordered_case_paths(
        args.baseline_dir,
        items,
        config_dir=args.baseline_config_dir,
    )
    candidate_paths, candidate_case_mapped = ordered_case_paths(
        args.candidate_dir,
        items,
        config_dir=args.candidate_config_dir,
    )
    count = min(len(items), len(baseline_paths), len(candidate_paths))
    if count <= 0:
        raise SystemExit("No matched images to evaluate.")
    if count != len(items) or count != len(baseline_paths) or count != len(candidate_paths):
        raise SystemExit(
            "Image count mismatch: "
            f"items={len(items)} baseline={len(baseline_paths)} candidate={len(candidate_paths)}"
        )

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    lpips_model = lpips.LPIPS(net="alex", spatial=False).to(device).eval()

    rows: list[dict[str, Any]] = []
    lpips_batches: dict[str, list[tuple[int, torch.Tensor, torch.Tensor]]] = {
        "mask": [],
        "background": [],
        "all": [],
    }
    lpips_values: dict[str, dict[int, float]] = {region: {} for region in lpips_batches}

    for index in range(count):
        item = items[index]
        base_img = load_rgb(baseline_paths[index])
        cand_img = load_rgb(candidate_paths[index], size=base_img.size)
        mask = load_mask(resolve_path(item["mask_image"]), base_img.size)
        base = np.asarray(base_img, dtype=np.float64) / 255.0
        cand = np.asarray(cand_img, dtype=np.float64) / 255.0
        diff2 = (cand - base) ** 2

        mask_weight = mask[..., None]
        bg_weight = 1.0 - mask_weight
        all_weight = np.ones_like(mask_weight)
        weights = {
            "mask": mask_weight,
            "background": bg_weight,
            "all": all_weight,
        }
        row: dict[str, Any] = {
            "index": index + 1,
            "case_id": int(item.get("case_id", item.get("global_index", index))),
            "baseline": str(baseline_paths[index]),
            "candidate": str(candidate_paths[index]),
            "mask_image": str(resolve_path(item["mask_image"])),
        }
        for region, weight in weights.items():
            denom = float(weight.sum() * 3.0 if weight.shape[-1] == 1 else weight.sum())
            if denom <= 0.0:
                mse = float("nan")
            else:
                mse = float((diff2 * weight).sum() / denom)
            row[f"mse_{region}"] = mse
            row[f"psnr_{region}"] = psnr_from_mse(mse) if math.isfinite(mse) else float("nan")

            if denom <= 0.0:
                row[f"lpips_{region}"] = float("nan")
                continue

            base_comp, cand_comp = masked_lpips_image(base, cand, mask, region)
            lpips_batches[region].append((index, image_tensor(base_comp), image_tensor(cand_comp)))
        rows.append(row)

    with torch.no_grad():
        for region, batch_items in lpips_batches.items():
            for start in range(0, len(batch_items), args.batch_size):
                chunk = batch_items[start : start + args.batch_size]
                indices = [item[0] for item in chunk]
                base_batch = torch.stack([item[1] for item in chunk]).to(device)
                cand_batch = torch.stack([item[2] for item in chunk]).to(device)
                scores = lpips_model(base_batch, cand_batch).detach().flatten().cpu().tolist()
                for index, score in zip(indices, scores):
                    lpips_values[region][index] = float(score)
                print(f"[REGION-LPIPS] {region} {min(start + len(chunk), len(batch_items))}/{len(batch_items)}", flush=True)

    for index, row in enumerate(rows):
        for region in lpips_batches:
            if index in lpips_values[region]:
                row[f"lpips_{region}"] = lpips_values[region][index]

    fieldnames = [
        "index",
        "case_id",
        "baseline",
        "candidate",
        "mask_image",
        "mse_mask",
        "psnr_mask",
        "lpips_mask",
        "mse_background",
        "psnr_background",
        "lpips_background",
        "mse_all",
        "psnr_all",
        "lpips_all",
    ]
    with (args.output_dir / "per_image_region_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: f"{row[key]:.10f}" if isinstance(row.get(key), float) and math.isfinite(row[key]) else row.get(key)
                    for key in fieldnames
                }
            )

    summary: dict[str, Any] = {
        "num_images": len(rows),
        "dataset": args.dataset,
        "protocol_path": str(args.protocol_path),
        "evaluation_ids": [int(row["case_id"]) for row in rows],
        "baseline_case_mapped": baseline_case_mapped,
        "candidate_case_mapped": candidate_case_mapped,
    }
    for region in ("mask", "background", "all"):
        for metric in ("mse", "psnr", "lpips"):
            stats = summarize([float(row[f"{metric}_{region}"]) for row in rows])
            summary[f"{metric}_{region}_n"] = stats["n"]
            summary[f"{metric}_{region}_mean"] = stats["mean"]
            summary[f"{metric}_{region}_std"] = stats["std"]

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    print(f"[REGION] wrote {args.output_dir}", flush=True)
    print(
        "[REGION] "
        f"PSNR_M={summary['psnr_mask_mean']:.6f} LPIPS_M={summary['lpips_mask_mean']:.6f} "
        f"PSNR_BG={summary['psnr_background_mean']:.6f} LPIPS_BG={summary['lpips_background_mean']:.6f} "
        f"PSNR_All={summary['psnr_all_mean']:.6f} LPIPS_All={summary['lpips_all_mean']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
