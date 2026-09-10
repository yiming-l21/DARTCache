#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = ROOT / "data" / "EditBench"
DEFAULT_OUTPUT_ROOT = ROOT / "EditBench_output"
PROMPT_COLUMNS = {
    "full": "prompt_full",
    "mask-simple": "prompt_mask-simple",
    "mask-rich": "prompt_mask-rich",
    "minus1": "prompt_minus1-attr",
    "minus2": "prompt_minus2-attr",
    "minus3": "prompt_minus3-attr",
}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def save_rgb(image_path, output_path, size):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    image.save(output_path)


def save_binary_mask(mask_path, output_path, size):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(mask_path)
    if image.mode == "RGBA":
        mask = image.getchannel("A")
    else:
        mask = image.convert("L")
    mask = mask.resize((size, size), Image.Resampling.NEAREST)
    mask = mask.point(lambda value: 255 if value > 127 else 0, mode="L")
    mask.save(output_path)


def read_rows(csv_path):
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def subset_names(split):
    if split == "all":
        return ["generated", "natural"]
    return [split]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--split", choices=["generated", "natural", "all"], default="all")
    parser.add_argument("--prompt-column", choices=sorted(PROMPT_COLUMNS), default="full")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if not dataset_root.is_dir():
        raise SystemExit(f"EditBench root not found: {dataset_root}")

    prompt_column = PROMPT_COLUMNS[args.prompt_column]
    split_label = args.split
    limit_label = "all" if args.limit <= 0 else str(args.limit)
    data_root = output_root / "data" / f"{split_label}_{limit_label}_{args.prompt_column}_{args.size}"
    config_path = data_root / "editbench_images.json"
    manifest_path = data_root / "manifest.json"
    if config_path.exists() and not args.overwrite:
        print(f"[PREP] config exists, reuse: {config_path}", flush=True)
        return

    items = []
    metadata_rows = []
    case_id = 0
    for subset in subset_names(args.split):
        rows = read_rows(dataset_root / f"annotations_{subset}.csv")
        for local_index, row in enumerate(rows):
            if args.limit > 0 and len(items) >= args.limit:
                break
            aos = row["aos"]
            source_path = dataset_root / f"references_{subset}" / f"{aos}.png"
            mask_path = dataset_root / f"masks_{subset}" / f"{aos}.png"
            if not source_path.is_file():
                raise SystemExit(f"Missing reference image: {source_path}")
            if not mask_path.is_file():
                raise SystemExit(f"Missing mask image: {mask_path}")
            stem = f"{case_id:05d}_{subset}_{aos.replace('/', '_')}"
            prepared_source = data_root / "source" / f"{stem}.png"
            prepared_mask = data_root / "masks" / f"{stem}_mask.png"
            save_rgb(source_path, prepared_source, args.size)
            save_binary_mask(mask_path, prepared_mask, args.size)
            prompt = str(row[prompt_column])
            item = {
                "case_id": case_id,
                "global_index": case_id,
                "editbench_index": local_index,
                "dataset": "editbench",
                "subset": subset,
                "aos": aos,
                "attribute": row["attribute"],
                "object_type": row["object_type"],
                "scene_type": row["scene_type"],
                "prompt": prompt,
                "prompt_full": row["prompt_full"],
                "prompt_mask_simple": row["prompt_mask-simple"],
                "prompt_mask_rich": row["prompt_mask-rich"],
                "prompt_column": prompt_column,
                "image": str(prepared_source),
                "mask_image": str(prepared_mask),
                "height": args.size,
                "width": args.size,
                "mask_policy": "dataset_binary_alpha",
                "text_condition_type": "target_text",
            }
            items.append(item)
            metadata_rows.append(
                {
                    "case_id": case_id,
                    "subset": subset,
                    "aos": aos,
                    "prompt": prompt,
                    "source": str(prepared_source),
                    "mask": str(prepared_mask),
                }
            )
            case_id += 1
        if args.limit > 0 and len(items) >= args.limit:
            break

    write_json(config_path, {"imgs": items})
    write_json(
        manifest_path,
        {
            "dataset": "EditBench",
            "dataset_root": str(dataset_root),
            "output_root": str(output_root),
            "split": args.split,
            "prompt_column": prompt_column,
            "num_items": len(items),
            "size": args.size,
            "mask_policy": "dataset_binary_alpha",
            "config": str(config_path),
            "metadata": metadata_rows,
        },
    )
    print(f"[PREP] wrote {len(items)} items", flush=True)
    print(f"[PREP] config={config_path}", flush=True)


if __name__ == "__main__":
    main()
