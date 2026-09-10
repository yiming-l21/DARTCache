#!/usr/bin/env python3
import argparse
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = ROOT / "data" / "TEdBench"
DEFAULT_OUTPUT_ROOT = ROOT / "TEdBench_output"


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def image_from_parquet_cell(value):
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"]))
        if value.get("path"):
            return Image.open(value["path"])
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))
    if isinstance(value, Image.Image):
        return value
    raise TypeError(f"Unsupported image cell type: {type(value)!r}")


def save_rgb(image, path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    image.save(path)


def save_full_mask(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (size, size), 255).save(path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--parquet", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    parquet_path = args.parquet.expanduser().resolve() if args.parquet else dataset_root / "val-00000-of-00001.parquet"
    if not parquet_path.is_file():
        raise SystemExit(f"TEdBench parquet not found: {parquet_path}")

    data_frame = pd.read_parquet(parquet_path)
    total = len(data_frame)
    limit = total if args.limit <= 0 else min(args.limit, total)
    data_root = output_root / "data" / f"val_{limit}_fullmask_{args.size}"
    config_path = data_root / "tedbench_images.json"
    manifest_path = data_root / "manifest.json"
    if config_path.exists() and not args.overwrite:
        print(f"[PREP] config exists, reuse: {config_path}", flush=True)
        return

    source_dir = data_root / "source"
    target_dir = data_root / "imagic_edited"
    mask_dir = data_root / "masks"
    items = []
    metadata_rows = []
    for index in range(limit):
        row = data_frame.iloc[index]
        source_path = source_dir / f"{index:05d}_source.png"
        target_path = target_dir / f"{index:05d}_imagic.png"
        mask_path = mask_dir / f"{index:05d}_fullmask.png"
        save_rgb(image_from_parquet_cell(row["original_image"]), source_path, args.size)
        save_rgb(image_from_parquet_cell(row["edited_image"]), target_path, args.size)
        save_full_mask(mask_path, args.size)
        prompt = str(row["caption"])
        item = {
            "case_id": index,
            "global_index": index,
            "tedbench_index": index,
            "dataset": "tedbench",
            "prompt": prompt,
            "image": str(source_path),
            "mask_image": str(mask_path),
            "target_image": str(target_path),
            "height": args.size,
            "width": args.size,
            "mask_policy": "full",
            "text_condition_type": "target_text",
        }
        items.append(item)
        metadata_rows.append(
            {
                "case_id": index,
                "prompt": prompt,
                "source": str(source_path),
                "mask": str(mask_path),
                "imagic_edited": str(target_path),
            }
        )

    write_json(config_path, {"imgs": items})
    write_json(
        manifest_path,
        {
            "dataset": "TEdBench",
            "dataset_root": str(dataset_root),
            "parquet": str(parquet_path),
            "output_root": str(output_root),
            "dataset_rows": total,
            "num_items": limit,
            "size": args.size,
            "mask_policy": "full",
            "config": str(config_path),
            "metadata": metadata_rows,
        },
    )
    print(f"[PREP] wrote {limit} items", flush=True)
    print(f"[PREP] config={config_path}", flush=True)


if __name__ == "__main__":
    main()
