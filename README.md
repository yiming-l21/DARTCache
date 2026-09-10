# DARTCache

**DARTCache: Dual-Stage Temporal Reuse Planning for Efficient Inversion-Based Editing**

**Accepted at ICLR 2027.**

Training-free acceleration for inversion-based image editing through unified refresh scheduling and stage-budget allocation.

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blue.svg)](https://iclr.cc/Conferences/2027)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

[Overview](#overview) · [Quick Start](#quick-start) · [Reproduce Main Results](#reproduce-main-results) · [Results](#results) · [Citation](#citation)

## Overview

**DARTCache** is a training-free framework for accelerating inversion-based image editing. These pipelines require repeated model evaluations during both **inversion** and **denoising**, creating two coupled planning decisions:

- **Refresh placement:** where should predictions be recomputed within each stage?
- **Stage allocation:** how should a shared computation budget be divided between inversion and denoising?

DARTCache addresses both decisions using **Temporal Variation Exposure (TVE)**, a trajectory-based surrogate derived from full-computation calibration runs. It constructs fixed refresh schedules without candidate-level editing replay or online schedule search.

On FLUX.1-dev with RF-Inversion and OT-RF, DARTCache achieves **2.80×** and **2.67×** end-to-end speedups, with full-image LPIPS of **0.1071** and **0.1374** relative to the corresponding full-inference outputs.

![Qualitative comparison](docs/figs/main.png)

*Qualitative examples comparing DARTCache with full inference and representative acceleration baselines.*

## Motivation

Inversion and denoising have different temporal dynamics. Within each stage, predictions change nonuniformly; across stages, the total magnitude of prediction variation can also differ substantially.

Uniform refresh intervals therefore cover unequal amounts of prediction variation, while equal stage budgets may spend computation inefficiently. These observations motivate a common planning criterion that adapts both refresh placement and stage allocation to each editing host.

![Dual-stage temporal prediction variation](docs/figs/dual_stage_temporal_variation.png)

*Temporal prediction variation is nonuniform within each stage and differs between inversion and denoising.*

## Method at a Glance

**TVE measures cumulative prediction variation between consecutive refresh positions.** DARTCache uses it in four steps:

1. **Trace.** Collect full-computation inversion and denoising trajectories on a small calibration set.
2. **Estimate variation.** Measure adjacent-step prediction changes and average them into host-specific temporal variation profiles.
3. **Place refreshes.** Construct schedules from cumulative-variation quantiles, approximately balancing exposure between refreshes within each stage.
4. **Allocate computation.** Evaluate feasible stage-budget splits using the same quadratic TVE objective and freeze the selected schedules.

During inference, the full Transformer runs only at the selected refresh positions. Other positions reuse the most recent prediction, while the host's latent updates, scheduler operations, conditioning controls, and OT guidance continue at their original steps.



The schedules are shared across evaluation cases. No per-case schedule selection or online optimization is required.

## Quick Start

### 1. Create the environment

From the repository root:

```bash
conda create -n dartcache python=3.10 -y
conda activate dartcache
python -m pip install -r requirements.txt
```

### 2. Download model weights

Both released hosts use [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev). Obtain access through the official model page, review its license, and download the weights:

```bash
hf auth login
hf download black-forest-labs/FLUX.1-dev \
  --local-dir weights/FLUX.1-dev
```

Older Hugging Face Hub releases provide the equivalent `huggingface-cli login` and `huggingface-cli download` commands.

Pass the local directory through `--weights-dir`. The RF-Inversion backend expects `flux1-dev.safetensors` and either `transformer/config.json` or `transformer_config.json` in that directory. Keep the other model components in the downloaded layout.

Model weights are not included in this repository and are governed by the **FLUX.1-dev Non-Commercial License**, separately from the repository's code license.

### 3. Prepare PIE-Bench

The PIE-Bench root should contain:

```text
PIEBench/
├── mapping_file.json
├── annotation_images/
└── masks/
```

See [Dataset Preparation](docs/data.md) for download sources and the complete directory layout.

### 4. Run the RF-Inversion pipeline

Single-GPU example:

```bash
python scripts/reproduce.py rf_inversion all \
  --datasets piebench \
  --gpus 0 \
  --weights-dir weights/FLUX.1-dev \
  --piebench-root /path/to/PIEBench \
  --output-root outputs/rf_inversion
```

The `all` stage prepares the protocol, collects full-reference traces, calibrates schedules, runs cached inference, and evaluates quality. This executes the benchmark pipeline; it is not a one-image demo.

## Supported Hosts

| Host | Backbone | Task | Runner name |
| --- | --- | --- | --- |
| RF-Inversion | FLUX.1-dev | Inversion-based image editing | `rf_inversion` |
| OT-RF | FLUX.1-dev | Optimal-transport-guided image editing | `ot_rf` |

Each host is calibrated independently. Use separate output roots so that its reference traces and schedules remain associated with the correct host.

## Reproduce Main Results

The main results reported below use **PIE-Bench**, with **70 calibration cases and 630 disjoint evaluation cases**. The schedules are frozen before evaluation.

For RF-Inversion, use the Quick Start command above. For OT-RF:

```bash
python scripts/reproduce.py ot_rf all \
  --datasets piebench \
  --gpus 0 \
  --weights-dir weights/FLUX.1-dev \
  --piebench-root /path/to/PIEBench \
  --output-root outputs/ot_rf
```

### Paper settings

| Setting | Value |
| --- | --- |
| GPU | NVIDIA H200 |
| Resolution | 512 × 512 |
| Precision | bfloat16 (BF16) |
| Batch size | 1 |
| PIE-Bench calibration / evaluation | 70 / 630, split seed 0 |
| Total fresh Transformer budget | 20 (`--total-budget 20`) |

End-to-end timing includes text encoding and VAE operations, and excludes model loading and image saving. Offline calibration is reported separately from inference latency.

### GPU configuration

The runners default to `--gpus 0,1,2,3,4,5,6,7`, with one shard per GPU. The examples explicitly use `--gpus 0`. To use eight GPUs, replace it with:

```bash
--gpus 0,1,2,3,4,5,6,7
```

### Inspect commands before inference

Append `--dry-run` to a reproduction command to inspect its commands and paths without launching model inference. For available options:

```bash
python scripts/reproduce.py rf_inversion --help
python scripts/reproduce.py ot_rf --help
```

## Offline Calibration and Evaluation

The pipeline stages are:

```text
protocol → trace → calibrate → show-allocation → static → quality
```

| Stage | Purpose |
| --- | --- |
| `protocol` | Prepare dataset and calibration/evaluation protocol files. |
| `trace` | Collect full-reference trajectories and outputs. |
| `calibrate` | Estimate temporal variation profiles and select refresh schedules. |
| `show-allocation` | Inspect the selected inversion/denoising allocation. |
| `static` | Run inference using the frozen schedules. |
| `quality` | Evaluate the generated outputs. |

To run one stage, replace `all` in the reproduction command with its stage name and retain the same host, dataset, model path, and output root. Run stages after their required inputs have been generated.

Once profiles are collected, the planner can construct schedules for different budgets without additional calibration model evaluations. Changes to the host, model, resolution, scheduler, guidance settings, or timestep grid should be validated and may require recalibration.

## Additional Dataset Adapters

The provided runner also exposes adapters for **TEdBench** and **EditBench**:

| Dataset | Root argument | Required inputs |
| --- | --- | --- |
| PIE-Bench | `--piebench-root` | `mapping_file.json`, `annotation_images/`, `masks/` |
| [TEdBench](https://huggingface.co/datasets/bahjat-kawar/tedbench) | `--tedbench-root` | Parquet data containing `original_image`, `edited_image`, and `caption` |
| EditBench | `--editbench-root` | `annotations_generated.csv` / `annotations_natural.csv`, `references_<subset>/`, `masks_<subset>/` |

The **70/630 split is specific to PIE-Bench**. Other datasets use their available cases and configured protocol; TEdBench contains 100 image/text editing examples. See [Dataset Preparation](docs/data.md) for details.

<details>
<summary>Run all dataset adapters</summary>

```bash
python scripts/reproduce.py rf_inversion all \
  --datasets all \
  --gpus 0 \
  --weights-dir weights/FLUX.1-dev \
  --piebench-root /path/to/PIEBench \
  --tedbench-root /path/to/TEdBench \
  --editbench-root /path/to/EditBench \
  --output-root outputs/rf_inversion
```

Replace `rf_inversion` with `ot_rf` and use `--output-root outputs/ot_rf` for the other host. These additional dataset adapters are separate from the PIE-Bench paper results summarized below.

</details>

## Results

### Main results on PIE-Bench

Fidelity is measured against the corresponding **full-inference host output**, rather than a dataset-provided edited image. Speedup is relative to the same host's full inference.

| Host | Speedup ↑ | Latency (s) ↓ | PSNRAll ↑ | LPIPSAll ↓ | LPIPSM ↓ |
| --- | --- | --- | --- | --- | --- |
| RF-Inversion + DARTCache | **2.80×** | **1.68** | 26.90 | 0.1071 | 0.0777 |
| OT-RF + DARTCache | **2.67×** | **1.51** | 24.67 | 0.1374 | 0.0706 |

Both results use a shared budget of 20 fresh Transformer evaluations, 70 calibration cases, and 630 held-out PIE-Bench cases. See the paper for baseline comparisons, speed–fidelity curves, and ablations. The paper additionally studies MagicBrush and U-Net-based editors; the runner instructions here focus on the two released FLUX hosts and the dataset adapters listed above.

### Output layout

Artifacts are written under `--output-root` (default: `outputs/`). At the default budget of 20, the layout is:

```text
<output-root>/
├── <dataset>_full/               # prepared dataset files
├── <dataset>_full_trace/         # full-reference outputs and manifests
├── calibration/<dataset>/       # variation profiles and allocation files
├── static/<dataset>/static_b20/  # cached inference outputs
└── quality/<dataset>/static_b20/ # quality metrics
```

Generated outputs under `outputs/` are excluded by `.gitignore`.

## Limitations

- TVE is a trajectory-based surrogate; it does not guarantee the best final-image quality over all possible schedules.
- Calibration is host- and configuration-specific. Transfer to a different setting may require validation or recalibration.
- Frozen schedules are shared across inputs and may be less suitable for atypical examples or distribution shifts.

## Acknowledgement

We thank the authors of RF-Inversion, [OT-RF](https://github.com/marianlupascu/OT-RF), [Hugging Face Diffusers](https://github.com/huggingface/diffusers), and the benchmark datasets for releasing their methods and resources. Third-party code provenance and license notices are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

If you find DARTCache useful, please cite:

```bibtex
@inproceedings{liu2027dartcache,
  title     = {{DARTCache}: Dual-Stage Temporal Reuse Planning for Efficient Inversion-Based Editing},
  author    = {Liu, Yiming and Wan, Ben and Xue, Jinbao and Chen, Hui and Ding, Guiguang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

DARTCache's original code is released under the [MIT License](LICENSE). Third-party components retain their respective licenses and attribution requirements; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the bundled [Apache 2.0 license](LICENSES/Apache-2.0.txt).

FLUX.1-dev weights are not distributed with this repository and are not covered by its MIT license. Obtain them separately from the [official model page](https://huggingface.co/black-forest-labs/FLUX.1-dev) and comply with the applicable model license.