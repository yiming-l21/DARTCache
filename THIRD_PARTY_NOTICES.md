# Third-Party Notices

This repository (DARTCache) is licensed under the MIT License (see `LICENSE`).
Several backend files adapt code from upstream projects under different licenses.
This file lists every adapted file, its upstream source, its license, and
whether it was modified. A copy of each license is provided under `LICENSES/`.

## 1. Hugging Face Diffusers (Apache License 2.0)

The RF-Inversion host backend under `dartcache/methods/rf_inversion/backend/`
adapts the FLUX pipeline and model implementation from Hugging Face Diffusers,
pinned at release `0.31.0` (see `requirements.txt`). The upstream repository is
<https://github.com/huggingface/diffusers>. A copy of the Apache License 2.0 is
provided in `LICENSES/Apache-2.0.txt`.

Apache 2.0 requires retaining the copyright notice, license, and a statement of
changes for modified files. The following files retain their upstream Apache 2.0
header and are derived from Diffusers `0.31.0`:

| File | Upstream source | Modified |
|------|-----------------|----------|
| `dartcache/methods/rf_inversion/backend/flux_inpaint_pipeline.py` | `diffusers/pipelines/flux/pipeline_flux_inpaint.py` | Yes — stripped to the RF-Inversion inpaint path, added prediction-tracing hooks and DARTCache cache control. |
| `dartcache/methods/rf_inversion/backend/flux_transformer.py` | `diffusers/models/transformers/flux_transformer.py` | Yes — added cache reuse / predefine hooks in the forward pass. |
| `dartcache/methods/rf_inversion/backend/flux_transformer_predefined.py` | `diffusers/models/transformers/flux_transformer.py` | Yes — variant of the above with predefined compute-step cache. |
| `dartcache/methods/rf_inversion/backend/flux_single_file_loader.py` | `diffusers/pipelines/flux/pipeline_flux.py` (single-file loader) | Yes — narrowed to local single-file loading for FLUX.1-dev. |
| `dartcache/methods/rf_inversion/backend/attention_processor.py` | `diffusers/models/attention_processor.py` | Yes — trimmed to the FLUX attention blocks used by this backend. |

The following files in the same directory are original DARTCache code and are
covered by the repository MIT license (no upstream header):

- `dartcache/methods/rf_inversion/backend/flux_forward.py`
- `dartcache/methods/rf_inversion/backend/inpaint.py`
- `dartcache/methods/rf_inversion/backend/cache/regions.py`
- `dartcache/methods/rf_inversion/backend/cache/runtime.py`

## 2. OT-RF (MIT License)

`dartcache/methods/ot_rf/pipeline.py` adapts the RF-Inversion and optimal-transport
pipeline released by [marianlupascu/OT-RF](https://github.com/marianlupascu/OT-RF)
at commit `90d3954ceb782da935593108235d83963ba4e0a4`.

Copyright (c) 2025 Lupascu Marian

The upstream implementation is licensed under the MIT License:

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

Modifications: integrated the OT guidance rule into a Diffusers `FluxPipeline`
subclass and added DARTCache prediction-cache hooks.

## 3. Model weights (not distributed)

FLUX.1-dev model weights are **not** included in this repository and are not
covered by the repository MIT license. Users must obtain them separately from
<https://huggingface.co/black-forest-labs/FLUX.1-dev> and comply with the
FLUX.1-dev model license, which is non-commercial.
