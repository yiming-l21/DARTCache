# Dataset Preparation

DARTCache reproduces results on three image-editing benchmarks. The reproduction
pipeline (`scripts/reproduce.py`) expects a root directory for each benchmark,
passed via `--piebench-root`, `--tedbench-root`, and `--editbench-root`. None of
the datasets are included in this repository.

The trace stage prepares each dataset automatically: it reads the raw benchmark
layout described below, resizes images to 512×512, and writes a prepared image
config plus a manifest under `outputs/`. You only need to provide the raw
benchmark roots.

A full reproduction uses 70 calibration cases and 630 evaluation cases per
benchmark (10% / 90% split, fixed by `calibration_fraction=0.10` and
`split_seed=0`).

## PIE-Bench

**Root argument:** `--piebench-root`

Required files inside the root:

```text
PIEBench/
├── mapping_file.json
├── annotation_images/
│   └── <category>/<image>.jpg
└── masks/
    └── mask-<id>.png
```

- `mapping_file.json` — PIE-Bench annotation mapping. The pipeline indexes it by
  case ID to recover each `original_prompt` (used as the inversion prompt).
- `annotation_images/` — source images referenced by relative path.
- `masks/` — binary edit masks referenced by relative path.

The repository ships `configs/prompt-guided/prompt_images.json`, which contains
700 entries with edit **prompts** and **relative** image/mask paths (no actual
images). The prompts are derived from PIE-Bench annotations. If you are unsure
whether PIE-Bench annotations permit redistribution with code, regenerate this
file from your local PIE-Bench copy instead of relying on the shipped version.

The trace stage resolves the relative `annotation_images/...` and `masks/...`
segments against `--piebench-root`, so the internal directory names must match.

## TdBench

**Root argument:** `--tedbench-root`

Required files inside the root:

```text
TEdBench/
└── val-00000-of-00001.parquet
```

The Parquet file must contain three columns:

| Column           | Type   | Description                          |
|------------------|--------|--------------------------------------|
| `original_image` | image  | Source image (bytes or path)         |
| `edited_image`   | image  | Reference edited image               |
| `caption`        | string | Edit instruction / target prompt     |

`prepare_tedbench.py` reads the Parquet with `pandas.read_parquet`, which
requires a Parquet engine — `pyarrow` is pinned in `requirements.txt`.

TEdBench uses a full (all-white) mask for every case. Pass
`--parquet` to point at a differently named file; the default is
`<root>/val-00000-of-00001.parquet`.

## EditBench

**Root argument:** `--editbench-root`

Required layout inside the root:

```text
EditBench/
├── annotations_generated.csv
├── annotations_natural.csv
├── references_generated/
│   └── <aos>.png
├── references_natural/
│   └── <aos>.png
├── masks_generated/
│   └── <aos>.png
└── masks_natural/
    └── <aos>.png
```

- `annotations_generated.csv` and `annotations_natural.csv` — EditBench metadata
  tables. Required columns include `aos`, `attribute`, `object_type`,
  `scene_type`, `prompt_full`, `prompt_mask-simple`, and `prompt_mask-rich`.
- `references_<subset>/` — source reference images keyed by `aos`.
- `masks_<subset>/` — binary masks keyed by `aos` (alpha or luminance channel,
  thresholded at 127).

Both the `generated` and `natural` subsets are used by default
(`--split all`). Masks are binarized and resized to 512×512 with nearest
interpolation; reference images are resized with Lanczos.

## Output directory

Prepared datasets are written under `<output-root>/<dataset>_full/data/...` and
trace artifacts under `<output-root>/<dataset>_full_trace/`. Both are covered by
`.gitignore` and should not be committed.
