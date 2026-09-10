from __future__ import annotations

import torch


NUM_DOUBLE_BLOCKS = 19
NUM_SINGLE_BLOCKS = 38
NUM_TRANSFORMER_BLOCKS = NUM_DOUBLE_BLOCKS + NUM_SINGLE_BLOCKS
TEXT_TOKEN_COUNT = 512


def cache_init(model_kwargs, num_steps, edit_idx=None):
    """Initialize the runtime cache state used by the modified FLUX transformer."""
    cache = {-1: {}}
    cache_index = {-1: {}, "layer_index": {}}
    attn_map = {-1: {}}
    cross_attn_map = {-1: {}}

    for layer in range(NUM_TRANSFORMER_BLOCKS):
        cache[-1][layer] = {}
        cache_index[-1][layer] = {}
        attn_map[-1][layer] = {}
        cross_attn_map[-1][layer] = {}

    cache_dic = {
        "attn_map": attn_map,
        "cross_attn_map": cross_attn_map,
        "norm": {-1: {}},
        "hw": model_kwargs.get("hw"),
        "cache_type": model_kwargs["cache_type"],
        "cache_index": cache_index,
        "cache": cache,
        "fresh_ratio_schedule": model_kwargs["ratio_scheduler"],
        "fresh_ratio": model_kwargs["fresh_ratio"],
        "fresh_threshold": model_kwargs["fresh_threshold"],
        "force_fresh": model_kwargs["force_fresh"],
        "soft_fresh_weight": model_kwargs["soft_fresh_weight"],
        "tailing_step": model_kwargs["tailing_step"],
        "full_steps": model_kwargs.get("full_steps"),
        "phase_full_steps": model_kwargs.get("phase_full_steps"),
        "phase_compute_steps": model_kwargs.get("phase_compute_steps"),
        "phase_num_steps": model_kwargs.get("phase_num_steps"),
        "denoise_reuse_noise": model_kwargs.get("denoise_reuse_noise", False),
        "process_indices": {},
    }
    current = {
        "num_steps": num_steps,
        "edit_base": model_kwargs.get("edit_base", 1),
        "edit_idx": edit_idx,
    }

    if cache_dic["cache_type"] == "ours_predefine":
        cache_dic["predefine_fresh_indices"] = {}

    return cache_dic, current


def cal_type(cache_dic, current):
    """Set current['type'] to 'full' or 'ToCa' for the current phase/step."""
    phase = current.get("phase")
    phase_full_steps = cache_dic.get("phase_full_steps")
    if phase is not None and phase_full_steps is not None and phase in phase_full_steps:
        current["type"] = "full" if current["step"] in set(phase_full_steps[phase]) else "ToCa"
        return

    full_steps = cache_dic.get("full_steps")
    if full_steps is not None:
        current["type"] = "full" if current["step"] in set(full_steps) else "ToCa"
        return

    first_step = current["step"] == 0
    tailing_step = current["step"] >= current["num_steps"] - cache_dic["tailing_step"]
    interval_step = current["step"] % cache_dic["fresh_threshold"] == 0
    current["type"] = "full" if first_step or tailing_step or interval_step else "ToCa"


def force_init(cache_dic, current, shape, device="cuda"):
    """Initialize freshness counters for a full-compute step."""
    cache_dic["cache_index"][-1][current["layer"]][current["module"]] = torch.zeros(
        shape[0],
        shape[1],
        dtype=torch.uint8,
        device=device,
    )

    linear_step_weight = 0.0 if cache_dic["fresh_ratio"] == 0 else 0.2
    step_factor = torch.tensor(
        1 - linear_step_weight + 2 * linear_step_weight * current["step"] / current["num_steps"]
    )
    cache_dic["cal_threshold"] = torch.round(cache_dic["fresh_threshold"] / step_factor)


def _fresh_ratio(cache_dic, current):
    schedule = cache_dic["fresh_ratio_schedule"]
    ratio = cache_dic["fresh_ratio"]
    if schedule == "constant":
        return ratio
    raise ValueError(f"Unsupported fresh ratio schedule for DARTCache runtime: {schedule!r}")


def _edit_weight(score, current, bonus_ratio=0.8):
    if "edit_idx_merged" in current:
        return score * current["edit_idx_merged"].to(score.device)

    edit_idx = current.get("edit_idx")
    if edit_idx is None:
        return score

    edit_base = current.get("edit_base", 1)
    for level, indices in enumerate(edit_idx):
        score[:, indices.to(score.device)] *= 1 + edit_base * bonus_ratio ** (1 + level)
    return score


def _selection_score(cache_dic, tokens, current):
    score = torch.rand(tokens.shape[0], tokens.shape[1], device=tokens.device)
    cache_index = cache_dic["cache_index"][-1][current["layer"]][current["module"]]
    score = score + cache_dic["soft_fresh_weight"] * cache_index.float().to(tokens.device) / cache_dic["fresh_threshold"]

    if current["module"] in {"mlp", "attn", "cross-attn", "norm"}:
        score = _edit_weight(score, current)
    return score


def _image_token_score(score, hw):
    if hw is None:
        if score.shape[1] == 4608:
            return score[:, :4096]
        if score.shape[1] == 1536:
            return score[:, :1024]
        if score.shape[1] == 256 + TEXT_TOKEN_COUNT:
            return score[:, :256]
        return score

    image_tokens = hw[0] * hw[1]
    return score[:, :image_tokens] if score.shape[1] != image_tokens else score


def _cache_key(cache_dic, current):
    phase = current.get("phase", "default") if cache_dic.get("phase_full_steps") else "default"
    return f"phase:{phase},step{current['step']},layer:{current['layer']},module:{current['module']}"


def cache_cutfresh(cache_dic, tokens, current):
    """Select fresh tokens for a partial-compute step."""
    layer = current["layer"]
    module = current["module"]
    ratio = torch.clamp(torch.tensor(_fresh_ratio(cache_dic, current), device=tokens.device), min=0, max=1)
    score = _image_token_score(_selection_score(cache_dic, tokens, current), cache_dic.get("hw"))

    indices = score.argsort(dim=-1, descending=True)
    topk = int(ratio * score.shape[1])
    fresh_indices = indices[:, :topk]
    cache_dic["process_indices"][f"step{current['step']},layer:{layer},module:{module}"] = fresh_indices

    cache_dic["cache_index"][-1][layer][module] += 1
    cache_dic["cache_index"][-1][layer][module].scatter_(
        dim=1,
        index=fresh_indices,
        src=torch.zeros_like(fresh_indices, dtype=torch.uint8, device=fresh_indices.device),
    )

    if module not in {"mlp", "attn", "cross-mlp", "cross-attn", "norm"}:
        raise ValueError(f"Unsupported cache module: {module}")

    fresh_indices_expand = fresh_indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
    return fresh_indices, torch.gather(tokens, dim=1, index=fresh_indices_expand)


def predefine_cache_cutfresh(cache_dic, tokens, current):
    fresh_indices = cache_dic["predefine_fresh_indices"][_cache_key(cache_dic, current)]
    fresh_indices_expand = fresh_indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
    return fresh_indices, torch.gather(tokens, dim=1, index=fresh_indices_expand)


def update_cache(fresh_indices, fresh_tokens, cache_dic, current, fresh_attn_map=None):
    """Scatter freshly computed tokens back into the layer/module cache."""
    layer = current["layer"]
    module = current["module"]
    if module not in {"attn", "cross-attn", "mlp", "cross-mlp", "norm"}:
        raise ValueError(f"Unsupported cache module: {module}")

    cache_dic["cache"][-1][layer][module].scatter_(
        dim=1,
        index=fresh_indices.unsqueeze(-1).expand(-1, -1, fresh_tokens.shape[-1]),
        src=fresh_tokens,
    )


def _predefine_phases(cache_dic, current):
    phase_full_steps = cache_dic.get("phase_full_steps")
    if phase_full_steps:
        return list(phase_full_steps.keys())
    return [current.get("phase", "default")]


def predefine_cache_fresh_indices(cache_dic, current):
    """Precompute fresh-token indices for the static EEdit-style path."""
    hw = cache_dic.get("hw")
    if hw is None:
        raise ValueError("hw is required to predefine fresh cache indices")

    device = "cuda"
    old_phase = current.get("phase")
    phase_num_steps = cache_dic.get("phase_num_steps") or {}
    phase_compute_steps = cache_dic.get("phase_compute_steps") or {}

    for phase in _predefine_phases(cache_dic, current):
        current["phase"] = phase
        num_steps = phase_num_steps.get(phase, current["num_steps"])
        compute_steps = phase_compute_steps.get(phase)
        compute_steps = set(compute_steps) if compute_steps is not None else None

        for step in range(num_steps):
            if compute_steps is not None and step not in compute_steps:
                continue

            current["step"] = step
            cal_type(cache_dic, current)

            if current["type"] == "full":
                _predefine_full_step(cache_dic, current, hw)
            else:
                _predefine_partial_step(cache_dic, current, hw, device)

    if old_phase is None:
        current.pop("phase", None)
    else:
        current["phase"] = old_phase


def _predefine_full_step(cache_dic, current, hw):
    for layer in range(NUM_DOUBLE_BLOCKS):
        current["layer"] = layer
        for module, shape in (
            ("attn", (1, hw[0] * hw[1])),
            ("mlp", (1, hw[0] * hw[1])),
            ("cross-attn", (1, TEXT_TOKEN_COUNT)),
            ("cross-mlp", (1, TEXT_TOKEN_COUNT)),
        ):
            current["module"] = module
            force_init(cache_dic, current, shape)

    for layer in range(NUM_DOUBLE_BLOCKS, NUM_TRANSFORMER_BLOCKS):
        current["layer"] = layer
        for module in ("norm", "attn", "mlp"):
            current["module"] = module
            force_init(cache_dic, current, (1, hw[0] * hw[1]))


def _predefine_partial_step(cache_dic, current, hw, device):
    for layer in range(NUM_TRANSFORMER_BLOCKS):
        current["layer"] = layer
        for module in ("norm", "attn", "mlp", "cross-attn", "cross-mlp"):
            current["module"] = module
            if layer < NUM_DOUBLE_BLOCKS:
                if module == "mlp":
                    score = torch.rand(1, hw[0] * hw[1], device=device)
                elif module == "cross-mlp":
                    score = torch.rand(1, TEXT_TOKEN_COUNT, device=device)
                else:
                    continue
            else:
                if module in {"norm", "mlp"}:
                    score = torch.rand(1, hw[0] * hw[1], device=device)
                else:
                    continue

            score += cache_dic["soft_fresh_weight"] * (
                cache_dic["cache_index"][-1][layer][module].float() / cache_dic["fresh_threshold"]
            )
            if module in {"mlp", "norm"}:
                score = _edit_weight(score, current)

            topk = int(torch.clamp(torch.tensor(_fresh_ratio(cache_dic, current)), min=0, max=1) * score.shape[1])
            fresh_indices = score.argsort(dim=-1, descending=True)[:, :topk]
            cache_dic["predefine_fresh_indices"][_cache_key(cache_dic, current)] = fresh_indices
            cache_dic["cache_index"][-1][layer][module] += 1
            cache_dic["cache_index"][-1][layer][module].scatter_(
                dim=1,
                index=fresh_indices,
                src=torch.zeros_like(fresh_indices, dtype=torch.uint8, device=fresh_indices.device),
            )
