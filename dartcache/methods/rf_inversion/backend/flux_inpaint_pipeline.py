# Copyright 2024 Black Forest Labs and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
import math
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import PIL.Image
import torch
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from diffusers.loaders import FluxLoraLoaderMixin, TextualInversionLoaderMixin
from diffusers.models.autoencoders import AutoencoderKL
from diffusers.models.transformers import FluxTransformer2DModel
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils import (
    USE_PEFT_BACKEND,
    is_torch_xla_available,
    logging,
    replace_example_docstring,
    scale_lora_layers,
    unscale_lora_layers,
)
from diffusers.utils.torch_utils import randn_tensor
from diffusers import DiffusionPipeline
from diffusers.pipelines.flux.pipeline_output import FluxPipelineOutput
import torch.nn.functional as F
from dartcache.core.tracing import dump_prediction_tensor
from dartcache.methods.rf_inversion.predictions import (
    canonical_denoising_prediction,
    canonical_inversion_prediction,
)

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

def _profile_timing_start(current, device):
    if current is None or current.get("profile_timing") is None:
        return None
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    return time.perf_counter()

def _profile_timing_stop(current, key, start_time, device):
    if start_time is None:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    timing = current.setdefault("profile_timing", {})
    timing[key] = float(timing.get(key, 0.0)) + float(time.perf_counter() - start_time)

def _dump_pred_tensor(current, phase, step, tensor, name=None):
    trace_root = current.get("pred_tensor_trace_dir")
    case_id = current.get("pred_tensor_trace_case_id")
    if not trace_root or case_id is None:
        return
    prefix = "pred" if name is None else str(name)
    dump_prediction_tensor(trace_root, case_id, phase, step, tensor, name=prefix)


def _dump_pred_tensor_extended(current, phase, step, name, tensor):
    if not current.get("pred_tensor_trace_extended", False):
        return
    _dump_pred_tensor(current, phase, step, tensor, name=name)

def normalize_inv_compute_steps(inv_compute_steps, num_steps):
    if inv_compute_steps is None:
        return None
    steps = sorted({int(step) for step in inv_compute_steps})
    invalid_steps = [step for step in steps if step < 0 or step >= num_steps]
    if invalid_steps:
        raise ValueError(
            f"inv_compute_steps contains invalid steps {invalid_steps}; valid range is [0, {num_steps - 1}]."
        )
    if 0 not in steps:
        raise ValueError("inv_compute_steps must include step 0 so the inversion velocity is initialized.")
    return set(steps)

def inv_loop_update_count(inv_compute_steps, num_steps):
    if inv_compute_steps is not None and max(inv_compute_steps) == num_steps - 1:
        return num_steps
    return num_steps - 1

def _normalize_adaptive_selection_constraint(config):
    constraint = config.get("selection_constraint", None)
    if constraint is None:
        return
    if isinstance(constraint, str):
        constraint = {"type": constraint}
    else:
        constraint = dict(constraint)
    constraint_type = constraint.get("type", "none")
    if constraint_type in (None, "none"):
        return
    if constraint_type != "rank_window":
        raise ValueError(f"Unknown adaptive selection_constraint.type: {constraint_type}")

    support = config["support"]
    support_index = config["support_index"]
    budget = config["budget"]
    skeleton_raw = constraint.get("skeleton", config.get("static_skeleton", config.get("static_skeleton_b10", None)))
    if skeleton_raw is None:
        raise ValueError("rank_window selection_constraint requires static_skeleton or selection_constraint.skeleton.")
    skeleton = [int(step) for step in skeleton_raw]
    if len(skeleton) != budget:
        raise ValueError(
            "rank_window selection_constraint requires a skeleton with exactly budget anchors; "
            f"got len={len(skeleton)} budget={budget}."
        )
    missing = [step for step in skeleton if step not in support_index]
    if missing:
        raise ValueError(f"rank_window selection_constraint skeleton contains steps outside support: {missing}.")

    distance = constraint.get("distance", "support_index")
    if distance not in ("support_index", "time"):
        raise ValueError(f"Unknown rank_window selection_constraint.distance: {distance}")

    radius_default = constraint.get("radius", 0)
    radii_raw = constraint.get("radii", None)
    if radii_raw is None:
        radii = [float(radius_default)] * budget
    elif isinstance(radii_raw, dict):
        radii = [float(radii_raw.get(str(rank), radii_raw.get(rank, radius_default))) for rank in range(budget)]
    else:
        radii = [float(radius) for radius in radii_raw]
        if len(radii) != budget:
            raise ValueError(
                "rank_window selection_constraint.radii must have exactly budget entries; "
                f"got len={len(radii)} budget={budget}."
            )
    if any(radius < 0 for radius in radii):
        raise ValueError("rank_window selection_constraint radius/radii must be non-negative.")

    windows = []
    for rank, (center, radius) in enumerate(zip(skeleton, radii)):
        if rank < len(config["warmup_anchors"]) or rank == budget - 1:
            windows.append([center])
            continue
        if distance == "support_index":
            center_index = support_index[center]
            window = [
                step for step in support
                if abs(support_index[step] - center_index) <= radius
            ]
        else:
            window = [step for step in support if abs(step - center) <= radius]
        if center not in window:
            window.append(center)
        windows.append(sorted(set(window)))

    config["selection_constraint"] = {
        "type": "rank_window",
        "distance": distance,
        "radius": float(radius_default),
        "radii": radii,
        "skeleton": skeleton,
    }
    config["selection_windows"] = windows
    config["selection_window_centers"] = skeleton

def normalize_inv_adaptive_config(inv_adaptive_config, num_steps):
    if inv_adaptive_config is None:
        return None
    config = dict(inv_adaptive_config)
    budget = int(config.get("budget", 10))
    terminal_step = int(config.get("terminal_step", num_steps - 2))
    horizon_step = int(config.get("horizon_step", terminal_step))
    warmup_anchors = [int(step) for step in config.get("warmup_anchors", [0])]
    if len(warmup_anchors) < 2:
        raise ValueError("inv_adaptive_config.warmup_anchors must include at least two anchors, e.g. [0, 5].")
    if warmup_anchors[0] != 0:
        raise ValueError("inv_adaptive_config.warmup_anchors must start with 0.")
    if budget < len(warmup_anchors) + 1:
        raise ValueError("inv_adaptive_config.budget must leave room for warmup anchors and the terminal anchor.")
    if terminal_step <= warmup_anchors[-1] or terminal_step >= num_steps:
        raise ValueError(
            f"inv_adaptive_config.terminal_step={terminal_step} is invalid for num_steps={num_steps} "
            f"and warmup={warmup_anchors}."
        )
    if horizon_step < terminal_step or horizon_step >= num_steps:
        raise ValueError(
            f"inv_adaptive_config.horizon_step={horizon_step} is invalid for terminal_step={terminal_step} "
            f"and num_steps={num_steps}."
        )
    r_bar_raw = config.get("r_bar", None)
    if r_bar_raw is None:
        raise ValueError("inv_adaptive_config.r_bar is required.")
    r_bar = {int(step): float(score) for step, score in r_bar_raw.items()}
    for step in range(1, horizon_step + 1):
        if step not in r_bar:
            raise ValueError(f"inv_adaptive_config.r_bar is missing step {step}.")
    config["budget"] = budget
    config["terminal_step"] = terminal_step
    config["horizon_step"] = horizon_step
    config["warmup_anchors"] = warmup_anchors
    config["r_bar"] = r_bar
    config["beta"] = float(config.get("beta", 0.5))
    config["gamma_min"] = float(config.get("gamma_min", 0.5))
    config["gamma_max"] = float(config.get("gamma_max", 2.0))
    config["gamma_smooth_alpha"] = float(config.get("gamma_smooth_alpha", 0.5))
    config["eps"] = float(config.get("eps", 1e-8))
    config["policy"] = config.get("policy", "tau")
    if config["policy"] not in ("tau", "posterior", "risk_clock"):
        raise ValueError(f"Unknown inv_adaptive_config.policy: {config['policy']}")
    config["online_denominator_mode"] = config.get("online_denominator_mode", "point")
    if config["online_denominator_mode"] not in ("point", "interval"):
        raise ValueError(
            "inv_adaptive_config.online_denominator_mode must be either 'point' or 'interval'."
        )
    if config["policy"] in ("posterior", "risk_clock"):
        default_support = list(range(0, terminal_step + 1)) if config["policy"] == "risk_clock" else warmup_anchors + [terminal_step]
        support = sorted({int(step) for step in config.get("support", default_support)})
        invalid_steps = [step for step in support if step < 0 or step >= num_steps]
        if invalid_steps:
            raise ValueError(
                f"inv_adaptive_config.support contains invalid steps {invalid_steps}; "
                f"valid range is [0, {num_steps - 1}]."
            )
        missing_warmup = [step for step in warmup_anchors if step not in support]
        if missing_warmup:
            raise ValueError(f"inv_adaptive_config.support is missing warmup anchors {missing_warmup}.")
        if terminal_step not in support:
            raise ValueError("inv_adaptive_config.support must include terminal_step.")
        if len(support) < budget:
            raise ValueError("inv_adaptive_config.support must contain at least budget candidate steps.")
        config["support"] = support
        config["support_index"] = {step: index for index, step in enumerate(support)}

        if config["policy"] == "risk_clock":
            static_skeleton = [
                int(step)
                for step in config.get("static_skeleton", config.get("static_skeleton_b10", []))
            ]
            if len(static_skeleton) != budget:
                raise ValueError(
                    "risk_clock requires static_skeleton with exactly budget anchors; "
                    f"got len={len(static_skeleton)} budget={budget}."
                )
            if static_skeleton[0] != warmup_anchors[0]:
                raise ValueError("risk_clock static_skeleton must start at the first warmup anchor.")
            if static_skeleton[-1] != terminal_step:
                raise ValueError("risk_clock static_skeleton must end at terminal_step.")
            missing_static = [step for step in static_skeleton if step not in config["support_index"]]
            if missing_static:
                raise ValueError(f"risk_clock support is missing static skeleton anchors {missing_static}.")
            if any(left >= right for left, right in zip(static_skeleton, static_skeleton[1:])):
                raise ValueError("risk_clock static_skeleton must be strictly increasing.")
            if any(anchor not in static_skeleton for anchor in warmup_anchors):
                raise ValueError("risk_clock warmup_anchors must be contained in static_skeleton.")

            total_prior_mass = sum(
                max(float(r_bar.get(step, config["eps"])), config["eps"])
                for step in range(1, horizon_step + 1)
            )
            config["static_skeleton"] = static_skeleton
            config["risk_clock_total_prior_mass"] = float(total_prior_mass)
            config["risk_clock_mu"] = float(total_prior_mass / max(budget - 1, 1))
            config["risk_clock_lambda"] = min(max(float(config.get("risk_clock_lambda", 0.5)), 0.0), 1.0)
            config["selection_eps"] = float(config.get("selection_eps", 1e-12))
            config["_risk_clock_observed_cumulative"] = 0.0
            config["online_evidence_metric"] = config.get("online_evidence_metric", "velocity_interval_delta_l1")
            _normalize_adaptive_selection_constraint(config)
            return config

        scores = {step: max(float(r_bar.get(step, config["eps"])), config["eps"]) for step in support}
        prior_weight_mode = config.get("prior_weight_mode", "raw")
        if prior_weight_mode == "raw":
            total = sum(scores.values())
            pi0 = {step: score / total for step, score in scores.items()}
        elif prior_weight_mode == "softmax":
            temperature = max(float(config.get("temperature", 0.008)), config["eps"])
            max_score = max(scores.values())
            exp_scores = {step: math.exp((score - max_score) / temperature) for step, score in scores.items()}
            total = sum(exp_scores.values())
            pi0 = {step: score / total for step, score in exp_scores.items()}
        elif prior_weight_mode == "calibrated_clock":
            static_skeleton = [
                int(step)
                for step in config.get("static_skeleton", config.get("static_skeleton_b10", []))
            ]
            if len(static_skeleton) < 2:
                raise ValueError("adaptive static_skeleton must include at least two anchors.")
            if static_skeleton[0] != warmup_anchors[0]:
                raise ValueError("adaptive static_skeleton must start at the first warmup anchor.")
            if static_skeleton[-1] != terminal_step:
                raise ValueError("adaptive static_skeleton must end at terminal_step.")
            missing_static = [step for step in static_skeleton if step not in support]
            if missing_static:
                raise ValueError(f"inv_adaptive_config.support is missing static skeleton anchors {missing_static}.")
            if any(left >= right for left, right in zip(static_skeleton, static_skeleton[1:])):
                raise ValueError("adaptive static_skeleton must be strictly increasing.")

            support_index = {step: index for index, step in enumerate(support)}
            clock_interpolation = config.get("clock_interpolation", "support_index")
            if clock_interpolation not in ("support_index", "time"):
                raise ValueError(f"Unknown inv_adaptive_config.clock_interpolation: {clock_interpolation}")
            skeleton_x = {
                step: float(support_index[step] if clock_interpolation == "support_index" else step)
                for step in static_skeleton
            }
            skeleton_c = {
                step: index / float(len(static_skeleton) - 1)
                for index, step in enumerate(static_skeleton)
            }
            clock_values = {}
            skeleton_cursor = 0
            for step in support:
                while (
                    skeleton_cursor + 1 < len(static_skeleton)
                    and step > static_skeleton[skeleton_cursor + 1]
                ):
                    skeleton_cursor += 1
                if step <= static_skeleton[0]:
                    clock_values[step] = 0.0
                elif step >= static_skeleton[-1]:
                    clock_values[step] = 1.0
                else:
                    left = static_skeleton[skeleton_cursor]
                    right = static_skeleton[skeleton_cursor + 1]
                    x_left = skeleton_x[left]
                    x_right = skeleton_x[right]
                    x_step = float(support_index[step] if clock_interpolation == "support_index" else step)
                    ratio = 0.0 if x_right == x_left else (x_step - x_left) / (x_right - x_left)
                    clock_values[step] = skeleton_c[left] + ratio * (skeleton_c[right] - skeleton_c[left])

            densities = {}
            previous_clock = clock_values[support[0]]
            densities[support[0]] = config["eps"]
            for step in support[1:]:
                density = max(clock_values[step] - previous_clock, config["eps"])
                densities[step] = density
                previous_clock = clock_values[step]
            total = sum(densities.values())
            pi0 = {step: density / total for step, density in densities.items()}
            config["static_skeleton"] = static_skeleton
            config["clock_interpolation"] = clock_interpolation
            config["clock_values"] = clock_values
        else:
            raise ValueError(f"Unknown inv_adaptive_config.prior_weight_mode: {prior_weight_mode}")
        prior_step_multipliers_raw = config.get("prior_step_multipliers", None)
        if prior_step_multipliers_raw:
            prior_step_multipliers = {
                int(step): float(multiplier)
                for step, multiplier in prior_step_multipliers_raw.items()
            }
            invalid_multiplier_steps = [
                step for step in prior_step_multipliers
                if step not in support
            ]
            if invalid_multiplier_steps:
                raise ValueError(
                    "inv_adaptive_config.prior_step_multipliers contains steps outside support: "
                    f"{invalid_multiplier_steps}."
                )
            invalid_multipliers = [
                step for step, multiplier in prior_step_multipliers.items()
                if multiplier < 0.0
            ]
            if invalid_multipliers:
                raise ValueError(
                    "inv_adaptive_config.prior_step_multipliers must be non-negative; "
                    f"invalid steps: {invalid_multipliers}."
                )
            pi0 = {
                step: max(pi0[step] * prior_step_multipliers.get(step, 1.0), config["eps"])
                for step in support
            }
            total = sum(pi0.values())
            pi0 = {step: prob / total for step, prob in pi0.items()}
            config["prior_step_multipliers"] = prior_step_multipliers
        config["prior_weight_mode"] = prior_weight_mode
        config["pi0"] = pi0
        config["log_pi0"] = {step: math.log(max(prob, config["eps"])) for step, prob in pi0.items()}
        config["eta"] = float(config.get("eta", 0.5))
        config["sigma"] = max(float(config.get("sigma", 3.0)), config["eps"])
        config["sigma_idx"] = max(float(config.get("sigma_idx", config["sigma"])), config["eps"])
        config["kernel_distance"] = config.get("kernel_distance", "time")
        if "sigma_idx" in inv_adaptive_config and "kernel_distance" not in inv_adaptive_config:
            config["kernel_distance"] = "index"
        if config["kernel_distance"] not in ("time", "index"):
            raise ValueError(f"Unknown inv_adaptive_config.kernel_distance: {config['kernel_distance']}")
        config["posterior_mix_lambda"] = min(max(float(config.get("posterior_mix_lambda", 0.8)), 0.0), 1.0)
        z_clip = config.get("z_clip", 2.0)
        config["z_clip"] = None if z_clip is None else float(z_clip)
        config["selection_eps"] = float(config.get("selection_eps", 1e-12))
        config["online_evidence_metric"] = config.get("online_evidence_metric", "ice_l1_direct")
        _normalize_adaptive_selection_constraint(config)
    return config

def normalize_denoise_adaptive_config(denoise_adaptive_config, num_steps):
    if denoise_adaptive_config is None:
        return None
    return normalize_inv_adaptive_config(denoise_adaptive_config, num_steps)

def adaptive_compute_set(inv_adaptive_config):
    if inv_adaptive_config is None:
        return None
    if inv_adaptive_config.get("policy") == "posterior":
        return set(inv_adaptive_config["support"])
    steps = list(inv_adaptive_config["warmup_anchors"])
    steps.extend(range(inv_adaptive_config["warmup_anchors"][-1] + 1, inv_adaptive_config["terminal_step"] + 1))
    return set(steps)

def choose_next_adaptive_anchor(current, anchors, inv_adaptive_config, ice_case):
    terminal_step = inv_adaptive_config["terminal_step"]
    budget = inv_adaptive_config["budget"]
    r_bar = inv_adaptive_config["r_bar"]
    eps = inv_adaptive_config["eps"]

    prior_now = max(float(r_bar[current]), eps)
    gamma_ratio = float(ice_case) / prior_now
    gamma_ratio = min(max(gamma_ratio, inv_adaptive_config["gamma_min"]), inv_adaptive_config["gamma_max"])
    gamma_smoothed = inv_adaptive_config["gamma_smooth_alpha"] * gamma_ratio + (
        1.0 - inv_adaptive_config["gamma_smooth_alpha"]
    )

    remaining_intervals = budget - len(anchors)
    r_remain = sum(float(r_bar[step]) for step in range(current + 1, terminal_step + 1))
    tau = r_remain / max(remaining_intervals, 1)
    tau_next = tau * (gamma_smoothed ** (-inv_adaptive_config["beta"]))

    mass = 0.0
    candidate = current + 1
    for step in range(current + 1, terminal_step + 1):
        mass += float(r_bar[step])
        if mass >= tau_next:
            candidate = step
            break

    remaining_after_candidate = budget - (len(anchors) + 1)
    max_candidate = terminal_step - remaining_after_candidate
    candidate = max(candidate, current + 1)
    candidate = min(candidate, max_candidate)
    return int(candidate), {
        "prior_now": prior_now,
        "ice_case": float(ice_case),
        "gamma_raw": gamma_ratio,
        "gamma": gamma_smoothed,
        "tau": tau,
        "tau_next": tau_next,
        "candidate": int(candidate),
    }

def _normalize_step_weights(weights, support, eps):
    safe_weights = {step: max(float(weights.get(step, 0.0)), eps) for step in support}
    total = sum(safe_weights.values())
    return {step: value / total for step, value in safe_weights.items()}

def _posterior_from_log_weights(log_weights, support, eps):
    max_log_weight = max(float(log_weights[step]) for step in support)
    weights = {step: math.exp(float(log_weights[step]) - max_log_weight) for step in support}
    return _normalize_step_weights(weights, support, eps)

def _risk_interval_mass(r_bar, start, end, eps):
    if start is None:
        return max(float(r_bar.get(end, eps)), eps)
    if end <= start:
        return eps
    mass = 0.0
    for step in range(int(start) + 1, int(end) + 1):
        mass += max(float(r_bar.get(step, eps)), eps)
    return max(mass, eps)

def _support_quantile_candidate(current, anchors, inv_adaptive_config, weights):
    support = inv_adaptive_config["support"]
    budget = inv_adaptive_config["budget"]
    eps = inv_adaptive_config["eps"]
    future = [step for step in support if step > current]
    selection_windows = inv_adaptive_config.get("selection_windows", None)
    active_window = None
    if selection_windows is not None:
        rank = len(anchors)
        if rank < len(selection_windows):
            active_window = [step for step in selection_windows[rank] if step in future]
            if active_window:
                future = active_window
    inv_adaptive_config["_last_active_selection_window"] = (
        [int(step) for step in active_window] if active_window else None
    )
    if not future:
        return inv_adaptive_config["terminal_step"], 1.0, 1.0

    remaining_calls = max(budget - len(anchors), 1)
    quantile = 1.0 / remaining_calls
    future_mass = sum(max(float(weights.get(step, 0.0)), 0.0) for step in future)
    if future_mass <= eps:
        norm_weights = {step: 1.0 / len(future) for step in future}
    else:
        norm_weights = {step: max(float(weights.get(step, 0.0)), 0.0) / future_mass for step in future}

    cumulative = 0.0
    cdf_before = 0.0
    candidate = future[-1]
    for step in future:
        cdf_before = cumulative
        cumulative += norm_weights[step]
        if cumulative + inv_adaptive_config.get("selection_eps", 0.0) >= quantile:
            candidate = step
            break

    candidate_pre_clamp = candidate
    cdf_before_pre_clamp = cdf_before
    cumulative_pre_clamp = cumulative
    min_index = next(index for index, step in enumerate(support) if step > current)
    remaining_after_candidate = budget - (len(anchors) + 1)
    max_index = len(support) - 1 - remaining_after_candidate
    if active_window:
        min_index = max(min_index, support.index(active_window[0]))
        max_index = min(max_index, support.index(active_window[-1]))
    candidate_index = support.index(candidate)
    candidate_index = max(candidate_index, min_index)
    candidate_index = min(candidate_index, max_index)
    if support[candidate_index] != candidate:
        cdf_before = sum(norm_weights[step] for step in future if step < support[candidate_index])
        cumulative = cdf_before + norm_weights[support[candidate_index]]
    return (
        int(support[candidate_index]),
        quantile,
        cdf_before,
        cumulative,
        int(candidate_pre_clamp),
        float(cdf_before_pre_clamp),
        float(cumulative_pre_clamp),
    )

def choose_next_posterior_anchor(current, anchors, inv_adaptive_config, ice_case, log_weights):
    support = inv_adaptive_config["support"]
    r_bar = inv_adaptive_config["r_bar"]
    eps = inv_adaptive_config["eps"]
    eta = inv_adaptive_config["eta"]
    sigma = inv_adaptive_config["sigma"]
    mix_lambda = inv_adaptive_config["posterior_mix_lambda"]

    previous_anchor = int(anchors[-2]) if len(anchors) >= 2 else None
    prior_now = max(float(r_bar.get(current, eps)), eps)
    prior_interval_mass = _risk_interval_mass(r_bar, previous_anchor, current, eps)
    denominator_mode = inv_adaptive_config.get("online_denominator_mode", "point")
    if denominator_mode == "interval":
        prior_denominator = prior_interval_mass
    else:
        prior_denominator = prior_now
    z_raw = math.log((float(ice_case) + eps) / prior_denominator)
    z = z_raw
    if inv_adaptive_config["z_clip"] is not None:
        z_clip = inv_adaptive_config["z_clip"]
        z = min(max(z, -z_clip), z_clip)

    support_index = inv_adaptive_config["support_index"]
    current_index = support_index[current]
    for step in support:
        if step > current:
            if inv_adaptive_config["kernel_distance"] == "index":
                distance = support_index[step] - current_index
                kernel = math.exp(-distance / inv_adaptive_config["sigma_idx"])
            else:
                kernel = math.exp(-(step - current) / sigma)
            log_weights[step] += eta * z * kernel

    posterior = _posterior_from_log_weights(log_weights, support, eps)
    pi0 = inv_adaptive_config["pi0"]
    mixed = {
        step: (1.0 - mix_lambda) * pi0[step] + mix_lambda * posterior[step]
        for step in support
    }
    mixed = _normalize_step_weights(mixed, support, eps)
    (
        candidate,
        quantile,
        cdf_before,
        cdf_at,
        candidate_pre_clamp,
        cdf_before_pre_clamp,
        cdf_at_pre_clamp,
    ) = _support_quantile_candidate(
        current=current,
        anchors=anchors,
        inv_adaptive_config=inv_adaptive_config,
        weights=mixed,
    )
    future_top = sorted(
        [(step, mixed[step]) for step in support if step > current],
        key=lambda item: item[1],
        reverse=True,
    )[:5]
    return int(candidate), {
        "policy": "posterior",
        "prior_now": prior_now,
        "prior_interval_mass": float(prior_interval_mass),
        "prior_denominator": float(prior_denominator),
        "online_denominator_mode": denominator_mode,
        "ice_case": float(ice_case),
        "z_raw": float(z_raw),
        "z": float(z),
        "eta": eta,
        "sigma": sigma,
        "sigma_idx": inv_adaptive_config["sigma_idx"],
        "kernel_distance": inv_adaptive_config["kernel_distance"],
        "posterior_mix_lambda": mix_lambda,
        "quantile": float(quantile),
        "cdf_before_selected": float(cdf_before),
        "cdf_at_selected": float(cdf_at),
        "margin_left": float(quantile - cdf_before),
        "margin_right": float(cdf_at - quantile),
        "candidate_pre_clamp": int(candidate_pre_clamp),
        "cdf_before_pre_clamp": float(cdf_before_pre_clamp),
        "cdf_at_pre_clamp": float(cdf_at_pre_clamp),
        "margin_left_pre_clamp": float(quantile - cdf_before_pre_clamp),
        "margin_right_pre_clamp": float(cdf_at_pre_clamp - quantile),
        "clamped": bool(candidate_pre_clamp != candidate),
        "candidate": int(candidate),
        "selection_constraint": inv_adaptive_config.get("selection_constraint"),
        "selection_window": inv_adaptive_config.get("_last_active_selection_window"),
        "future_top_weights": [[int(step), float(weight)] for step, weight in future_top],
    }

def choose_next_risk_clock_anchor(current, anchors, inv_adaptive_config, observed_interval_drift):
    r_bar = inv_adaptive_config["r_bar"]
    eps = inv_adaptive_config["eps"]
    support = inv_adaptive_config["support"]
    support_index = inv_adaptive_config["support_index"]
    terminal_step = inv_adaptive_config["terminal_step"]
    horizon_step = inv_adaptive_config.get("horizon_step", terminal_step)
    budget = inv_adaptive_config["budget"]
    static_skeleton = inv_adaptive_config["static_skeleton"]
    base_mu = inv_adaptive_config["risk_clock_mu"]
    correction_lambda = inv_adaptive_config["risk_clock_lambda"]

    interval_rank = max(len(anchors) - 1, 0)
    observed_cumulative = float(inv_adaptive_config.get("_risk_clock_observed_cumulative", 0.0))
    observed_cumulative += float(observed_interval_drift)
    inv_adaptive_config["_risk_clock_observed_cumulative"] = observed_cumulative

    clock_mismatch = observed_cumulative - interval_rank * base_mu
    corrected_mu = base_mu - correction_lambda * clock_mismatch
    corrected_mu = max(corrected_mu, eps)

    mass = 0.0
    future = [step for step in support if step > current]
    candidate_pre_clamp = terminal_step
    for step in future:
        mass += max(float(r_bar.get(step, eps)), eps)
        if mass + inv_adaptive_config.get("selection_eps", 0.0) >= corrected_mu:
            candidate_pre_clamp = step
            break
    if candidate_pre_clamp == terminal_step and terminal_step < horizon_step:
        mass += sum(
            max(float(r_bar.get(step, eps)), eps)
            for step in range(terminal_step + 1, int(horizon_step) + 1)
        )

    min_index = support_index[current] + 1
    remaining_after_candidate = budget - (len(anchors) + 1)
    max_index = len(support) - 1 - remaining_after_candidate

    active_window = None
    selection_windows = inv_adaptive_config.get("selection_windows", None)
    if selection_windows is not None:
        rank = len(anchors)
        if rank < len(selection_windows):
            active_window = [step for step in selection_windows[rank] if step in future]
            if active_window:
                min_index = max(min_index, support_index[active_window[0]])
                max_index = min(max_index, support_index[active_window[-1]])
    inv_adaptive_config["_last_active_selection_window"] = (
        [int(step) for step in active_window] if active_window else None
    )

    candidate_index = support_index.get(candidate_pre_clamp, len(support) - 1)
    candidate_index = max(candidate_index, min_index)
    candidate_index = min(candidate_index, max_index)
    candidate = int(support[candidate_index])

    offline_next = static_skeleton[min(len(anchors), len(static_skeleton) - 1)]
    return candidate, {
        "policy": "risk_clock",
        "observed_interval_drift": float(observed_interval_drift),
        "observed_cumulative": float(observed_cumulative),
        "base_mu": float(base_mu),
        "interval_rank": int(interval_rank),
        "clock_mismatch": float(clock_mismatch),
        "risk_clock_lambda": float(correction_lambda),
        "corrected_mu": float(corrected_mu),
        "prior_interval_mass_to_candidate_pre_clamp": float(mass),
        "offline_next_anchor": int(offline_next),
        "candidate_pre_clamp": int(candidate_pre_clamp),
        "candidate": int(candidate),
        "clamped": bool(candidate_pre_clamp != candidate),
        "selection_constraint": inv_adaptive_config.get("selection_constraint"),
        "selection_window": inv_adaptive_config.get("_last_active_selection_window"),
    }

def should_compute_denoise_noise(current):
    if not current.get("denoise_reuse_noise", False):
        return True
    if current.get("denoise_adaptive_config") is not None:
        return current["step"] == current.get("denoise_adaptive_next_anchor")
    cache_dic = current.get("cache_dic", None)
    if cache_dic is None:
        return True
    phase = current.get("phase", None)
    phase_full_steps = cache_dic.get("phase_full_steps", None)
    if phase is not None and phase_full_steps is not None and phase in phase_full_steps:
        return current["step"] in set(phase_full_steps[phase])
    full_steps = cache_dic.get("full_steps", None)
    if full_steps is not None:
        return current["step"] in set(full_steps)
    return current["step"] == 0 or current["step"] >= current["num_steps"] - cache_dic["tailing_step"]

def _denoise_dce_metric(diff, weight=None):
    diff = diff.detach().float()
    abs_diff = diff.abs()
    sq_diff = diff * diff
    if weight is None:
        return {
            "l1": float(abs_diff.mean().item()),
            "l2": float(torch.sqrt(sq_diff.mean()).item()),
        }
    weight = weight.detach().float()
    while weight.ndim < diff.ndim:
        weight = weight.unsqueeze(-1)
    weight = weight.expand_as(diff)
    denom = weight.sum().clamp_min(1.0)
    return {
        "l1": float((abs_diff * weight).sum().div(denom).item()),
        "l2": float(torch.sqrt((sq_diff * weight).sum().div(denom)).item()),
    }

def _denoise_dce_region_weight(mask, diff, region):
    if region == "all":
        return None
    if mask is None:
        return None
    base = mask.detach().float()
    if base.shape != diff.shape:
        while base.ndim < diff.ndim:
            base = base.unsqueeze(-1)
        base = base.expand_as(diff)
    if region == "mask":
        return (base > 0.5).float()
    if region == "context":
        return (base <= 0.5).float()
    raise ValueError(f"Unknown denoise DCE region: {region}")

def _denoise_online_noise_delta_l1(noise_pred, previous_noise_pred, mask, region):
    diff = noise_pred.detach().float() - previous_noise_pred.detach().float()
    weight = _denoise_dce_region_weight(mask, diff, region)
    return _denoise_dce_metric(diff, weight)["l1"]

def _denoise_dce_add_metrics(row, prefix, diff, mask):
    for region in ("all", "mask", "context"):
        try:
            metrics = _denoise_dce_metric(diff, _denoise_dce_region_weight(mask, diff, region))
        except Exception:
            metrics = {"l1": float("nan"), "l2": float("nan")}
        row[f"{prefix}_{region}_l1"] = metrics["l1"]
        row[f"{prefix}_{region}_l2"] = metrics["l2"]

def _denoise_model_output_from_noise(noise_pred, latents, y_0, t_i, eta_t, use_rf_inversion):
    if not use_rf_inversion:
        return noise_pred
    v_t_cond = (y_0 - latents) / (1 - t_i)
    v_hat_t = -canonical_denoising_prediction(noise_pred, v_t_cond, eta_t)
    return -v_hat_t

def _denoise_current_step_index(scheduler, timestep):
    step_index = scheduler.step_index
    if step_index is None:
        step_index = scheduler.index_for_timestep(timestep)
    return step_index

def _denoise_euler_preview(scheduler, model_output, timestep, latents, dtype):
    step_index = _denoise_current_step_index(scheduler, timestep)
    sigma = scheduler.sigmas[step_index].to(device=latents.device, dtype=torch.float32)
    sigma_next = scheduler.sigmas[step_index + 1].to(device=latents.device, dtype=torch.float32)
    preview = latents.float() + (sigma_next - sigma) * model_output.float()
    return preview.to(dtype)

def _denoise_scale_noise_after_preview_step(scheduler, timestep, image_latents, noise, dtype):
    step_index = _denoise_current_step_index(scheduler, timestep)
    sigma_next = scheduler.sigmas[step_index + 1].to(device=image_latents.device, dtype=torch.float32)
    while sigma_next.ndim < image_latents.ndim:
        sigma_next = sigma_next.unsqueeze(-1)
    scaled = sigma_next * noise.float() + (1.0 - sigma_next) * image_latents.float()
    return scaled.to(dtype)

def _denoise_dce_oracle_noise(
    pipeline,
    latents,
    timestep,
    guidance,
    pooled_prompt_embeds,
    prompt_embeds,
    text_ids,
    latent_image_ids,
    step,
    num_steps,
):
    oracle_current = {
        "phase": "denoise_oracle",
        "step": int(step),
        "num_steps": int(num_steps),
    }
    oracle_kwargs = {
        "use_attn_map": False,
        "use_cache": False,
        "current": oracle_current,
    }
    return pipeline.transformer(
        hidden_states=latents,
        timestep=timestep / 1000,
        guidance=guidance,
        pooled_projections=pooled_prompt_embeds,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=latent_image_ids,
        joint_attention_kwargs=oracle_kwargs,
        return_dict=False,
    )[0]

EXAMPLE_DOC_STRING = """
    Examples:
        ```py
        >>> import torch
        >>> from diffusers import FluxInpaintPipeline
        >>> from diffusers.utils import load_image

        >>> pipe = FluxInpaintPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
        >>> pipe.to("cuda")
        >>> prompt = "Face of a yellow cat, high resolution, sitting on a park bench"
        >>> img_url = "https://raw.githubusercontent.com/CompVis/latent-diffusion/main/data/inpainting_examples/overture-creations-5sI6fQgYIuo.png"
        >>> mask_url = "https://raw.githubusercontent.com/CompVis/latent-diffusion/main/data/inpainting_examples/overture-creations-5sI6fQgYIuo_mask.png"
        >>> source = load_image(img_url)
        >>> mask = load_image(mask_url)
        >>> image = pipe(prompt=prompt, image=source, mask_image=mask).images[0]
        >>> image.save("flux_inpainting.png")
        ```
"""


# Copied from diffusers.pipelines.flux.pipeline_flux.calculate_shift
def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.16,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img.retrieve_latents
def retrieve_latents(
    encoder_output: torch.Tensor, generator: Optional[torch.Generator] = None, sample_mode: str = "sample"
):
    if hasattr(encoder_output, "latent_dist") and sample_mode == "sample":
        return encoder_output.latent_dist.sample(generator)
    elif hasattr(encoder_output, "latent_dist") and sample_mode == "argmax":
        return encoder_output.latent_dist.mode()
    elif hasattr(encoder_output, "latents"):
        return encoder_output.latents
    else:
        raise AttributeError("Could not access latents of provided encoder_output")


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    r"""
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`List[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`List[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


class FluxInpaintPipeline(DiffusionPipeline, FluxLoraLoaderMixin):
    r"""
    The Flux pipeline for image inpainting.

    Reference: https://blackforestlabs.ai/announcing-black-forest-labs/

    Args:
        transformer ([`FluxTransformer2DModel`]):
            Conditional Transformer (MMDiT) architecture to denoise the encoded image latents.
        scheduler ([`FlowMatchEulerDiscreteScheduler`]):
            A scheduler to be used in combination with `transformer` to denoise the encoded image latents.
        vae ([`AutoencoderKL`]):
            Variational Auto-Encoder (VAE) Model to encode and decode images to and from latent representations.
        text_encoder ([`CLIPTextModel`]):
            [CLIP](https://huggingface.co/docs/transformers/model_doc/clip#transformers.CLIPTextModel), specifically
            the [clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) variant.
        text_encoder_2 ([`T5EncoderModel`]):
            [T5](https://huggingface.co/docs/transformers/en/model_doc/t5#transformers.T5EncoderModel), specifically
            the [google/t5-v1_1-xxl](https://huggingface.co/google/t5-v1_1-xxl) variant.
        tokenizer (`CLIPTokenizer`):
            Tokenizer of class
            [CLIPTokenizer](https://huggingface.co/docs/transformers/en/model_doc/clip#transformers.CLIPTokenizer).
        tokenizer_2 (`T5TokenizerFast`):
            Second Tokenizer of class
            [T5TokenizerFast](https://huggingface.co/docs/transformers/en/model_doc/t5#transformers.T5TokenizerFast).
    """

    model_cpu_offload_seq = "text_encoder->text_encoder_2->transformer->vae"
    _optional_components = []
    _callback_tensor_inputs = ["latents", "prompt_embeds"]
     
    def __init__(
        self,
        scheduler: FlowMatchEulerDiscreteScheduler,
        vae: AutoencoderKL,
        text_encoder: CLIPTextModel,
        tokenizer: CLIPTokenizer,
        text_encoder_2: T5EncoderModel,
        tokenizer_2: T5TokenizerFast,
        transformer: FluxTransformer2DModel,
    ):
        super().__init__()

        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
            tokenizer=tokenizer,
            tokenizer_2=tokenizer_2,
            transformer=transformer,
            scheduler=scheduler,
        )
        self.vae_scale_factor = (
            2 ** (len(self.vae.config.block_out_channels) - 1) if hasattr(self, "vae") and self.vae is not None else 8
        )
        # Flux latents are turned into 2x2 patches and packed. This means the latent width and height has to be divisible
        # by the patch size. So the vae scale factor is multiplied by the patch size to account for this
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor * 2)
        self.mask_processor = VaeImageProcessor(
            vae_scale_factor=self.vae_scale_factor * 2,
            vae_latent_channels=self.vae.config.latent_channels,
            do_normalize=False,
            do_binarize=True,
            do_convert_grayscale=True,
        )
        self.tokenizer_max_length = (
            self.tokenizer.model_max_length if hasattr(self, "tokenizer") and self.tokenizer is not None else 77
        )
        self.default_sample_size = 128
    def controlled_forward_ode(self, 
                               image_latents,
                               latent_image_ids,
                               sigmas,
                               gamma,
                               null_prompt_embeds,
                               null_pooled_prompt_embeds,
                               null_text_ids,
                               timesteps,
                               guidance,
                               height,
                               width,
                               joint_attention_kwargs,
                               skip_T=1,
                               inv_compute_steps=None,
                               inv_adaptive_config=None,
                               mask=None,
                               ):

        """
        Eq 8 dY_t = [u_t(Y_t) + γ(u_t(Y_t|y_1) - u_t(Y_t))]dt
        """
        device = image_latents.device
        batch_size = image_latents.shape[0]
        Y_t = image_latents.clone()
        y_1 = torch.randn_like(Y_t)
        current = joint_attention_kwargs['current']
        if guidance is not None:
            guidance = guidance.expand(batch_size)
            
        if timesteps.shape[0] == 1:
            N = timesteps.shape[1]
        elif len(timesteps.shape) == 1:
            N = timesteps.shape[0]
        else:
            raise ValueError(f"timesteps.shape: {timesteps.shape}, sigmas.shape: {sigmas.shape}")
           
        inv_adaptive_config = normalize_inv_adaptive_config(inv_adaptive_config, N)
        inv_compute_steps = normalize_inv_compute_steps(inv_compute_steps, N)
        if inv_adaptive_config is not None:
            inv_compute_steps = adaptive_compute_set(inv_adaptive_config)
        old_phase = current.get('phase', None)
        current['phase'] = 'inversion'
        adaptive_anchors = None
        next_adaptive_anchor = None
        previous_Y_t = None
        previous_u_hat_t = None
        adaptive_log_weights = None
        inv_ice_trace_enabled = bool(current.get("inv_ice_trace_enabled", False))
        previous_refresh_u_hat_t = None
        previous_refresh_step = None
        if inv_adaptive_config is not None:
            adaptive_anchors = []
            next_adaptive_anchor = inv_adaptive_config["warmup_anchors"][0]
            if inv_adaptive_config.get("policy") == "posterior":
                adaptive_log_weights = dict(inv_adaptive_config["log_pi0"])
            current["inv_adaptive_anchors"] = adaptive_anchors
            current["inv_adaptive_trace"] = []
        if inv_ice_trace_enabled:
            current["inv_ice_trace"] = []
        num_inversion_updates = inv_loop_update_count(inv_compute_steps, N)
        for i in range(num_inversion_updates): # enumerate(timesteps):
            current['step'] = i
            loop_start_Y_t = Y_t.detach().clone()
            t_i = torch.tensor(i / (N), dtype=Y_t.dtype, device=device)
            dt = torch.tensor(1 / (N), dtype=Y_t.dtype, device=device)
            if inv_adaptive_config is not None:
                should_compute = (i == next_adaptive_anchor)
            else:
                should_compute = (i in inv_compute_steps) if inv_compute_steps is not None else (i % skip_T == 0 or i == N-2)
            if should_compute:
                u_t_i = self.transformer(
                    hidden_states=Y_t, 
                    timestep=t_i.repeat(batch_size), 
                    guidance=guidance,
                    pooled_projections=null_pooled_prompt_embeds,
                    encoder_hidden_states=null_prompt_embeds,
                    txt_ids=null_text_ids,
                    img_ids=latent_image_ids,
                    joint_attention_kwargs=joint_attention_kwargs,
                    return_dict=False,                
                )[0]
            u_t_i_cond = (y_1 - Y_t) / (1 - t_i)

            assert u_t_i.shape[2]==64, f"u_t_i.shape: {u_t_i.shape}"
            assert u_t_i_cond.shape[2]==64, f"u_t_i_cond.shape: {u_t_i_cond.shape}"
            u_hat_t_i = canonical_inversion_prediction(u_t_i, u_t_i_cond, gamma)
            if should_compute:
                _dump_pred_tensor(current, "inversion", i, u_hat_t_i)
                _dump_pred_tensor_extended(current, "inversion", i, "u_t", u_t_i)
                _dump_pred_tensor_extended(current, "inversion", i, "u_t_cond", u_t_i_cond)
                _dump_pred_tensor_extended(current, "inversion", i, "dt_u_t", dt * u_t_i)
                _dump_pred_tensor_extended(current, "inversion", i, "dt_raw_cache_update", dt * (1 - gamma) * u_t_i)
                _dump_pred_tensor_extended(current, "inversion", i, "u_hat_t", u_hat_t_i)
                _dump_pred_tensor_extended(current, "inversion", i, "dt_u_hat_t", dt * u_hat_t_i)
            if should_compute and previous_Y_t is not None and inv_ice_trace_enabled:
                with torch.no_grad():
                    closure_prev = Y_t - dt * u_hat_t_i
                    ice_l1_direct = torch.mean(torch.abs(closure_prev - previous_Y_t)).detach().float().item()
                    velocity_delta_l1 = torch.mean(
                        torch.abs(u_hat_t_i.detach().float() - previous_u_hat_t.detach().float())
                    ).item() if previous_u_hat_t is not None else float("nan")
                    ice_l1_velocity_equiv = float(dt.detach().float().item()) * velocity_delta_l1 if previous_u_hat_t is not None else float("nan")
                    current["inv_ice_trace"].append(
                        {
                            "step": int(i),
                            "prev_step": int(i - 1),
                            "timestep_ratio": float(t_i.detach().float().item()),
                            "dt": float(dt.detach().float().item()),
                            "ice_l1_direct": float(ice_l1_direct),
                            "ice_l1_velocity_equiv": float(ice_l1_velocity_equiv),
                            "velocity_delta_l1": float(velocity_delta_l1),
                            "prediction_type": "controller_aware_velocity_u_hat",
                        }
                    )
            if should_compute and inv_adaptive_config is not None:
                adaptive_anchors.append(i)
                current["inv_adaptive_anchors"] = adaptive_anchors
                cached_u_hat_t = previous_refresh_u_hat_t
                cached_refresh_step = previous_refresh_step
                if i == inv_adaptive_config["terminal_step"]:
                    next_adaptive_anchor = inv_adaptive_config["terminal_step"]
                elif len(adaptive_anchors) >= inv_adaptive_config["budget"] - 1:
                    next_adaptive_anchor = inv_adaptive_config["terminal_step"]
                elif previous_Y_t is not None:
                    closure_prev = Y_t - dt * u_hat_t_i
                    ice_case = torch.mean(torch.abs(closure_prev - previous_Y_t)).detach().float().item()
                    velocity_delta_case = torch.mean(
                        torch.abs(u_hat_t_i.detach().float() - previous_u_hat_t.detach().float())
                    ).item() if previous_u_hat_t is not None else float("nan")
                    online_evidence_metric = inv_adaptive_config.get("online_evidence_metric", "ice_l1_direct")
                    if online_evidence_metric == "ice_l1_direct":
                        online_evidence = ice_case
                    elif online_evidence_metric == "velocity_delta_l1":
                        online_evidence = velocity_delta_case
                    elif online_evidence_metric == "velocity_interval_delta_l1":
                        if cached_u_hat_t is None:
                            online_evidence = velocity_delta_case
                        else:
                            online_evidence = torch.mean(
                                torch.abs(u_hat_t_i.detach().float() - cached_u_hat_t.detach().float())
                            ).item()
                    else:
                        raise ValueError(
                            f"Unknown inv_adaptive_config.online_evidence_metric: {online_evidence_metric}"
                        )
                    if inv_adaptive_config.get("policy") == "posterior":
                        next_anchor, adaptive_info = choose_next_posterior_anchor(
                            current=i,
                            anchors=adaptive_anchors,
                            inv_adaptive_config=inv_adaptive_config,
                            ice_case=online_evidence,
                            log_weights=adaptive_log_weights,
                        )
                    elif inv_adaptive_config.get("policy") == "risk_clock":
                        next_anchor, adaptive_info = choose_next_risk_clock_anchor(
                            current=i,
                            anchors=adaptive_anchors,
                            inv_adaptive_config=inv_adaptive_config,
                            observed_interval_drift=online_evidence,
                        )
                    else:
                        next_anchor, adaptive_info = choose_next_adaptive_anchor(
                            current=i,
                            anchors=adaptive_anchors,
                            inv_adaptive_config=inv_adaptive_config,
                            ice_case=online_evidence,
                        )
                    adaptive_info["anchor"] = int(i)
                    adaptive_info["previous_anchor"] = (
                        int(cached_refresh_step) if cached_refresh_step is not None else None
                    )
                    adaptive_info["evidence_metric"] = online_evidence_metric
                    adaptive_info["online_evidence"] = float(online_evidence)
                    adaptive_info["ice_l1_direct"] = float(ice_case)
                    adaptive_info["velocity_delta_l1"] = float(velocity_delta_case)
                    adaptive_info["anchors_so_far"] = [int(anchor) for anchor in adaptive_anchors]
                    current["inv_adaptive_trace"].append(adaptive_info)
                    next_adaptive_anchor = next_anchor
                else:
                    warmup_anchors = inv_adaptive_config["warmup_anchors"]
                    warmup_index = warmup_anchors.index(i)
                    if warmup_index + 1 < len(warmup_anchors):
                        next_adaptive_anchor = warmup_anchors[warmup_index + 1]
                previous_refresh_u_hat_t = u_hat_t_i.detach().clone()
                previous_refresh_step = i
            Y_t = Y_t + u_hat_t_i * dt # (sigmas[i] - sigmas[i+1])
            previous_Y_t = loop_start_Y_t
            previous_u_hat_t = u_hat_t_i.detach().clone()
        if old_phase is None:
            current.pop('phase', None)
        else:
            current['phase'] = old_phase
        return Y_t
    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._get_t5_prompt_embeds
    def _get_t5_prompt_embeds(
        self,
        prompt: Union[str, List[str]] = None,
        num_images_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self._execution_device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        if isinstance(self, TextualInversionLoaderMixin):
            prompt = self.maybe_convert_prompt(prompt, self.tokenizer_2)

        text_inputs = self.tokenizer_2(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_length=False,
            return_overflowing_tokens=False,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer_2(prompt, padding="longest", return_tensors="pt").input_ids

        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(text_input_ids, untruncated_ids):
            removed_text = self.tokenizer_2.batch_decode(untruncated_ids[:, self.tokenizer_max_length - 1 : -1])
            logger.warning(
                "The following part of your input was truncated because `max_sequence_length` is set to "
                f" {max_sequence_length} tokens: {removed_text}"
            )

        prompt_embeds = self.text_encoder_2(text_input_ids.to(device), output_hidden_states=False)[0]

        dtype = self.text_encoder_2.dtype
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

        _, seq_len, _ = prompt_embeds.shape

        # duplicate text embeddings and attention mask for each generation per prompt, using mps friendly method
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        return prompt_embeds

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._get_clip_prompt_embeds
    def _get_clip_prompt_embeds(
        self,
        prompt: Union[str, List[str]],
        num_images_per_prompt: int = 1,
        device: Optional[torch.device] = None,
    ):
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        if isinstance(self, TextualInversionLoaderMixin):
            prompt = self.maybe_convert_prompt(prompt, self.tokenizer)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer_max_length,
            truncation=True,
            return_overflowing_tokens=False,
            return_length=False,
            return_tensors="pt",
        )

        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer(prompt, padding="longest", return_tensors="pt").input_ids
        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(text_input_ids, untruncated_ids):
            removed_text = self.tokenizer.batch_decode(untruncated_ids[:, self.tokenizer_max_length - 1 : -1])
            logger.warning(
                "The following part of your input was truncated because CLIP can only handle sequences up to"
                f" {self.tokenizer_max_length} tokens: {removed_text}"
            )
        prompt_embeds = self.text_encoder(text_input_ids.to(device), output_hidden_states=False)

        # Use pooled output of CLIPTextModel
        prompt_embeds = prompt_embeds.pooler_output
        prompt_embeds = prompt_embeds.to(dtype=self.text_encoder.dtype, device=device)

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, -1)

        return prompt_embeds

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline.encode_prompt
    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        prompt_2: Union[str, List[str]],
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        max_sequence_length: int = 512,
        lora_scale: Optional[float] = None,
    ):
        r"""

        Args:
            prompt (`str` or `List[str]`, *optional*):
                prompt to be encoded
            prompt_2 (`str` or `List[str]`, *optional*):
                The prompt or prompts to be sent to the `tokenizer_2` and `text_encoder_2`. If not defined, `prompt` is
                used in all text-encoders
            device: (`torch.device`):
                torch device
            num_images_per_prompt (`int`):
                number of images that should be generated per prompt
            prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated pooled text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting.
                If not provided, pooled text embeddings will be generated from `prompt` input argument.
            lora_scale (`float`, *optional*):
                A lora scale that will be applied to all LoRA layers of the text encoder if LoRA layers are loaded.
        """
        device = device or self._execution_device

        # set lora scale so that monkey patched LoRA
        # function of text encoder can correctly access it
        if lora_scale is not None and isinstance(self, FluxLoraLoaderMixin):
            self._lora_scale = lora_scale

            # dynamically adjust the LoRA scale
            if self.text_encoder is not None and USE_PEFT_BACKEND:
                scale_lora_layers(self.text_encoder, lora_scale)
            if self.text_encoder_2 is not None and USE_PEFT_BACKEND:
                scale_lora_layers(self.text_encoder_2, lora_scale)

        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt_embeds is None:
            prompt_2 = prompt_2 or prompt
            prompt_2 = [prompt_2] if isinstance(prompt_2, str) else prompt_2

            # We only use the pooled prompt output from the CLIPTextModel
            pooled_prompt_embeds = self._get_clip_prompt_embeds(
                prompt=prompt,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
            )
            prompt_embeds = self._get_t5_prompt_embeds(
                prompt=prompt_2,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
            )

        if self.text_encoder is not None:
            if isinstance(self, FluxLoraLoaderMixin) and USE_PEFT_BACKEND:
                # Retrieve the original scale by scaling back the LoRA layers
                unscale_lora_layers(self.text_encoder, lora_scale)

        if self.text_encoder_2 is not None:
            if isinstance(self, FluxLoraLoaderMixin) and USE_PEFT_BACKEND:
                # Retrieve the original scale by scaling back the LoRA layers
                unscale_lora_layers(self.text_encoder_2, lora_scale)

        dtype = self.text_encoder.dtype if self.text_encoder is not None else self.transformer.dtype
        text_ids = torch.zeros(prompt_embeds.shape[1], 3).to(device=device, dtype=dtype)

        return prompt_embeds, pooled_prompt_embeds, text_ids

    # Copied from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3_inpaint.StableDiffusion3InpaintPipeline._encode_vae_image
    def _encode_vae_image(self, image: torch.Tensor, generator: torch.Generator):
        if isinstance(generator, list):
            image_latents = [
                retrieve_latents(self.vae.encode(image[i : i + 1]), generator=generator[i])
                for i in range(image.shape[0])
            ]
            image_latents = torch.cat(image_latents, dim=0)
        else:
            image_latents = retrieve_latents(self.vae.encode(image), generator=generator)

        image_latents = (image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor

        return image_latents

    # Copied from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3_img2img.StableDiffusion3Img2ImgPipeline.get_timesteps
    def get_timesteps(self, num_inference_steps, strength, device):
        # get the original timestep using init_timestep
        init_timestep = min(num_inference_steps * strength, num_inference_steps)

        t_start = int(max(num_inference_steps - init_timestep, 0))
        timesteps = self.scheduler.timesteps[t_start * self.scheduler.order :]
        sigmas = self.scheduler.sigmas[t_start * self.scheduler.order :]
        if hasattr(self.scheduler, "set_begin_index"):
            self.scheduler.set_begin_index(t_start * self.scheduler.order)

        return timesteps, sigmas, num_inference_steps - t_start

    def check_inputs(
        self,
        prompt,
        prompt_2,
        image,
        mask_image,
        strength,
        height,
        width,
        output_type,
        prompt_embeds=None,
        pooled_prompt_embeds=None,
        callback_on_step_end_tensor_inputs=None,
        padding_mask_crop=None,
        max_sequence_length=None,
    ):
        if strength < 0 or strength > 1:
            raise ValueError(f"The value of strength should in [0.0, 1.0] but is {strength}")

        if height % (self.vae_scale_factor * 2) != 0 or width % (self.vae_scale_factor * 2) != 0:
            logger.warning(
                f"`height` and `width` have to be divisible by {self.vae_scale_factor * 2} but are {height} and {width}. Dimensions will be resized accordingly"
            )

        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt_2 is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt_2`: {prompt_2} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")
        elif prompt_2 is not None and (not isinstance(prompt_2, str) and not isinstance(prompt_2, list)):
            raise ValueError(f"`prompt_2` has to be of type `str` or `list` but is {type(prompt_2)}")

        if prompt_embeds is not None and pooled_prompt_embeds is None:
            raise ValueError(
                "If `prompt_embeds` are provided, `pooled_prompt_embeds` also have to be passed. Make sure to generate `pooled_prompt_embeds` from the same text encoder that was used to generate `prompt_embeds`."
            )

        if padding_mask_crop is not None:
            if not isinstance(image, PIL.Image.Image):
                raise ValueError(
                    f"The image should be a PIL image when inpainting mask crop, but is of type" f" {type(image)}."
                )
            if not isinstance(mask_image, PIL.Image.Image):
                raise ValueError(
                    f"The mask image should be a PIL image when inpainting mask crop, but is of type"
                    f" {type(mask_image)}."
                )
            if output_type != "pil":
                raise ValueError(f"The output type should be PIL when inpainting mask crop, but is" f" {output_type}.")

        if max_sequence_length is not None and max_sequence_length > 512:
            raise ValueError(f"`max_sequence_length` cannot be greater than 512 but is {max_sequence_length}")

    @staticmethod
    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._prepare_latent_image_ids
    def _prepare_latent_image_ids(batch_size, height, width, device, dtype):
        latent_image_ids = torch.zeros(height, width, 3)
        latent_image_ids[..., 1] = latent_image_ids[..., 1] + torch.arange(height)[:, None]
        latent_image_ids[..., 2] = latent_image_ids[..., 2] + torch.arange(width)[None, :]

        latent_image_id_height, latent_image_id_width, latent_image_id_channels = latent_image_ids.shape

        latent_image_ids = latent_image_ids.reshape(
            latent_image_id_height * latent_image_id_width, latent_image_id_channels
        )

        return latent_image_ids.to(device=device, dtype=dtype)

    @staticmethod
    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._pack_latents
    def _pack_latents(latents, batch_size, num_channels_latents, height, width):
        latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)

        return latents

    @staticmethod
    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._unpack_latents
    def _unpack_latents(latents, height, width, vae_scale_factor):
        batch_size, num_patches, channels = latents.shape

        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (vae_scale_factor * 2))
        width = 2 * (int(width) // (vae_scale_factor * 2))

        latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)

        latents = latents.reshape(batch_size, channels // (2 * 2), height, width)

        return latents

    def prepare_latents(
        self,
        image,
        timestep,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (self.vae_scale_factor * 2))
        width = 2 * (int(width) // (self.vae_scale_factor * 2))
        
        image = image.to(device=device, dtype=dtype)
        image_latents = self._encode_vae_image(image=image, generator=generator)
        
        # The shape of the noise should match the shape of the image_latents, not the transformer's input channels
        shape = image_latents.shape
        latent_image_ids = self._prepare_latent_image_ids(batch_size, height // 2, width // 2, device, dtype)


        if batch_size > image_latents.shape[0] and batch_size % image_latents.shape[0] == 0:
            # expand init_latents for batch_size
            additional_image_per_prompt = batch_size // image_latents.shape[0]
            image_latents = torch.cat([image_latents] * additional_image_per_prompt, dim=0)
        elif batch_size > image_latents.shape[0] and batch_size % image_latents.shape[0] != 0:
            raise ValueError(
                f"Cannot duplicate `image` of batch size {image_latents.shape[0]} to {batch_size} text prompts."
            )
        else:
            image_latents = torch.cat([image_latents], dim=0)

        if latents is None:
            noise = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
            latents = self.scheduler.scale_noise(image_latents, timestep, noise)
        else:
            noise = latents.to(device)
            latents = noise

        noise = self._pack_latents(noise, batch_size, num_channels_latents, height, width)
        image_latents = self._pack_latents(image_latents, batch_size, num_channels_latents, height, width)
        latents = self._pack_latents(latents, batch_size, num_channels_latents, height, width)
        return latents, noise, image_latents, latent_image_ids

    def prepare_mask_latents(
        self,
        mask,
        masked_image,
        batch_size,
        num_channels_latents,
        num_images_per_prompt,
        height,
        width,
        dtype,
        device,
        generator,
    ):
        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (self.vae_scale_factor * 2))
        width = 2 * (int(width) // (self.vae_scale_factor * 2))
        # resize the mask to latents shape as we concatenate the mask to the latents
        # we do that before converting to dtype to avoid breaking in case we're using cpu_offload
        # and half precision
        mask = torch.nn.functional.interpolate(mask, size=(height, width))
        mask = mask.to(device=device, dtype=dtype)

        batch_size = batch_size * num_images_per_prompt

        masked_image = masked_image.to(device=device, dtype=dtype)

        if masked_image.shape[1] == 16:
            masked_image_latents = masked_image
        else:
            masked_image_latents = retrieve_latents(self.vae.encode(masked_image), generator=generator)

        masked_image_latents = (masked_image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor

        # duplicate mask and masked_image_latents for each generation per prompt, using mps friendly method
        if mask.shape[0] < batch_size:
            if not batch_size % mask.shape[0] == 0:
                raise ValueError(
                    "The passed mask and the required batch size don't match. Masks are supposed to be duplicated to"
                    f" a total batch size of {batch_size}, but {mask.shape[0]} masks were passed. Make sure the number"
                    " of masks that you pass is divisible by the total requested batch size."
                )
            mask = mask.repeat(batch_size // mask.shape[0], 1, 1, 1)
        if masked_image_latents.shape[0] < batch_size:
            if not batch_size % masked_image_latents.shape[0] == 0:
                raise ValueError(
                    "The passed images and the required batch size don't match. Images are supposed to be duplicated"
                    f" to a total batch size of {batch_size}, but {masked_image_latents.shape[0]} images were passed."
                    " Make sure the number of images that you pass is divisible by the total requested batch size."
                )
            masked_image_latents = masked_image_latents.repeat(batch_size // masked_image_latents.shape[0], 1, 1, 1)

        # aligning device to prevent device errors when concating it with the latent model input
        masked_image_latents = masked_image_latents.to(device=device, dtype=dtype)
        masked_image_latents = self._pack_latents(
            masked_image_latents,
            batch_size,
            num_channels_latents,
            height,
            width,
        )
        mask = self._pack_latents(
            mask.repeat(1, num_channels_latents, 1, 1),
            batch_size,
            num_channels_latents,
            height,
            width,
        )

        return mask, masked_image_latents

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def joint_attention_kwargs(self):
        return self._joint_attention_kwargs

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def interrupt(self):
        return self._interrupt

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def gen(
        self,
        prompt: Union[str, List[str]] = None,
        prompt_2: Optional[Union[str, List[str]]] = None,
        inversion_prompt: Optional[Union[str, List[str]]] = None,
        image: PipelineImageInput = None,
        mask_image: PipelineImageInput = None,
        masked_image_latents: PipelineImageInput = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        
        use_rf_inversion: bool = True,
        eta: float = 1.0,
        gamma: float = 1.0,
        start_timestep: int = 0,
        stop_timestep: int = 4,
        mask_timestep: int = 18,
        padding_mask_crop: Optional[int] = None,
        strength: float = 1.0,
        num_inference_steps: int = 28,
        sigmas: Optional[List[float]] = None,
        guidance_scale: float = 7.0,
        num_images_per_prompt: Optional[int] = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
        skip_T: int = 1,
        skip_T_fwd: int = 1,
        inv_compute_steps: Optional[List[int]] = None,
        inv_adaptive_config: Optional[Dict[str, Any]] = None,
        denoise_adaptive_config: Optional[Dict[str, Any]] = None,
        denoise_full_steps: Optional[List[int]] = None,
    ):
        r"""
        Function invoked when calling the pipeline for generation.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
                instead.
            prompt_2 (`str` or `List[str]`, *optional*):
                The prompt or prompts to be sent to `tokenizer_2` and `text_encoder_2`. If not defined, `prompt` is
                will be used instead
            image (`torch.Tensor`, `PIL.Image.Image`, `np.ndarray`, `List[torch.Tensor]`, `List[PIL.Image.Image]`, or `List[np.ndarray]`):
                `Image`, numpy array or tensor representing an image batch to be used as the starting point. For both
                numpy array and pytorch tensor, the expected value range is between `[0, 1]` If it's a tensor or a list
                or tensors, the expected shape should be `(B, C, H, W)` or `(C, H, W)`. If it is a numpy array or a
                list of arrays, the expected shape should be `(B, H, W, C)` or `(H, W, C)` It can also accept image
                latents as `image`, but if passing latents directly it is not encoded again.
            mask_image (`torch.Tensor`, `PIL.Image.Image`, `np.ndarray`, `List[torch.Tensor]`, `List[PIL.Image.Image]`, or `List[np.ndarray]`):
                `Image`, numpy array or tensor representing an image batch to mask `image`. White pixels in the mask
                are repainted while black pixels are preserved. If `mask_image` is a PIL image, it is converted to a
                single channel (luminance) before use. If it's a numpy array or pytorch tensor, it should contain one
                color channel (L) instead of 3, so the expected shape for pytorch tensor would be `(B, 1, H, W)`, `(B,
                H, W)`, `(1, H, W)`, `(H, W)`. And for numpy array would be for `(B, H, W, 1)`, `(B, H, W)`, `(H, W,
                1)`, or `(H, W)`.
            mask_image_latent (`torch.Tensor`, `List[torch.Tensor]`):
                `Tensor` representing an image batch to mask `image` generated by VAE. If not provided, the mask
                latents tensor will ge generated by `mask_image`.
            height (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
                The height in pixels of the generated image. This is set to 1024 by default for the best results.
            width (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
                The width in pixels of the generated image. This is set to 1024 by default for the best results.
            padding_mask_crop (`int`, *optional*, defaults to `None`):
                The size of margin in the crop to be applied to the image and masking. If `None`, no crop is applied to
                image and mask_image. If `padding_mask_crop` is not `None`, it will first find a rectangular region
                with the same aspect ration of the image and contains all masked area, and then expand that area based
                on `padding_mask_crop`. The image and mask_image will then be cropped based on the expanded area before
                resizing to the original image size for inpainting. This is useful when the masked area is small while
                the image is large and contain information irrelevant for inpainting, such as background.
            strength (`float`, *optional*, defaults to 1.0):
                Indicates extent to transform the reference `image`. Must be between 0 and 1. `image` is used as a
                starting point and more noise is added the higher the `strength`. The number of denoising steps depends
                on the amount of noise initially added. When `strength` is 1, added noise is maximum and the denoising
                process runs for the full number of iterations specified in `num_inference_steps`. A value of 1
                essentially ignores `image`.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            sigmas (`List[float]`, *optional*):
                Custom sigmas to use for the denoising process with schedulers which support a `sigmas` argument in
                their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is passed
                will be used.
            guidance_scale (`float`, *optional*, defaults to 7.0):
                Guidance scale as defined in [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
                `guidance_scale` is defined as `w` of equation 2. of [Imagen
                Paper](https://arxiv.org/pdf/2205.11487.pdf). Guidance scale is enabled by setting `guidance_scale >
                1`. Higher guidance scale encourages to generate images that are closely linked to the text `prompt`,
                usually at the expense of lower image quality.
            num_images_per_prompt (`int`, *optional*, defaults to 1):
                The number of images to generate per prompt.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                One or a list of [torch generator(s)](https://pytorch.org/docs/stable/generated/torch.Generator.html)
                to make generation deterministic.
            latents (`torch.FloatTensor`, *optional*):
                Pre-generated noisy latents, sampled from a Gaussian distribution, to be used as inputs for image
                generation. Can be used to tweak the same generation with different prompts. If not provided, a latents
                tensor will ge generated by sampling using the supplied random `generator`.
            prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated pooled text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting.
                If not provided, pooled text embeddings will be generated from `prompt` input argument.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generate image. Choose between
                [PIL](https://pillow.readthedocs.io/en/stable/): `PIL.Image.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.flux.FluxPipelineOutput`] instead of a plain tuple.
            joint_attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            callback_on_step_end (`Callable`, *optional*):
                A function that calls at the end of each denoising steps during the inference. The function is called
                with the following arguments: `callback_on_step_end(self: DiffusionPipeline, step: int, timestep: int,
                callback_kwargs: Dict)`. `callback_kwargs` will include a list of all tensors as specified by
                `callback_on_step_end_tensor_inputs`.
            callback_on_step_end_tensor_inputs (`List`, *optional*):
                The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
                will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
                `._callback_tensor_inputs` attribute of your pipeline class.
            max_sequence_length (`int` defaults to 512): Maximum sequence length to use with the `prompt`.

        Examples:

        Returns:
            [`~pipelines.flux.FluxPipelineOutput`] or `tuple`: [`~pipelines.flux.FluxPipelineOutput`] if `return_dict`
            is True, otherwise a `tuple`. When returning a tuple, the first element is a list with the generated
            images.
        """
        

        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            prompt_2,
            image,
            mask_image,
            strength,
            height,
            width,
            output_type=output_type,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            padding_mask_crop=padding_mask_crop,
            max_sequence_length=max_sequence_length,
        )

        self._guidance_scale = guidance_scale
        self._joint_attention_kwargs = joint_attention_kwargs
        self._interrupt = False

        # 2. Preprocess mask and image
        if padding_mask_crop is not None:
            crops_coords = self.mask_processor.get_crop_region(mask_image, width, height, pad=padding_mask_crop)
            resize_mode = "fill"
        else:
            crops_coords = None
            resize_mode = "default"

        original_image = image
        init_image = self.image_processor.preprocess(
            image, height=height, width=width, crops_coords=crops_coords, resize_mode=resize_mode
        )
        init_image = init_image.to(dtype=torch.float32)

        # 3. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        lora_scale = (
            self.joint_attention_kwargs.get("scale", None) if self.joint_attention_kwargs is not None else None
        )
        (
            prompt_embeds,
            pooled_prompt_embeds,
            text_ids,
        ) = self.encode_prompt(
            prompt=prompt,
            prompt_2=prompt_2,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
            lora_scale=lora_scale,
        )
        (
            inversion_prompt_embeds,
            inversion_pooled_prompt_embeds,
            inversion_text_ids,
        ) = self.encode_prompt(
            prompt=inversion_prompt if inversion_prompt is not None else prompt,
            prompt_2=inversion_prompt if inversion_prompt is not None else prompt_2,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
            lora_scale=lora_scale,
        )
        # 4.Prepare timesteps
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        image_seq_len = (int(height) // self.vae_scale_factor // 2) * (int(width) // self.vae_scale_factor // 2)
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.base_image_seq_len,
            self.scheduler.config.max_image_seq_len,
            self.scheduler.config.base_shift,
            self.scheduler.config.max_shift,
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        timesteps,sigmas2, num_inference_steps = self.get_timesteps(num_inference_steps, strength, device)
        if num_inference_steps < 1:
            raise ValueError(
                f"After adjusting the num_inference_steps by strength parameter: {strength}, the number of pipeline"
                f"steps is {num_inference_steps} which is < 1 and not appropriate for this pipeline."
            )
        latent_timestep = timesteps[:1].repeat(batch_size * num_images_per_prompt)
        # 5. Prepare latent variables
        num_channels_latents = self.vae.config.latent_channels
        num_channels_transformer = self.transformer.config.in_channels

        latents, noise, image_latents, latent_image_ids = self.prepare_latents(
            init_image,
            latent_timestep,
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )
        mask_condition = self.mask_processor.preprocess(
            mask_image, height=height, width=width, resize_mode=resize_mode, crops_coords=crops_coords
        )

        if masked_image_latents is None:
            masked_image = init_image * (mask_condition < 0.5)
        else:
            masked_image = masked_image_latents

        mask, masked_image_latents = self.prepare_mask_latents(
            mask_condition,
            masked_image,
            batch_size,
            num_channels_latents,
            num_images_per_prompt,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
        )
        
        # handle guidance
        if self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        else:
            guidance = None
            
        current_for_profile = None
        if joint_attention_kwargs is not None:
            current_for_profile = joint_attention_kwargs.get('current')
        inv_time=None
        if use_rf_inversion:
            profile_start = _profile_timing_start(current_for_profile, device)
            latents= self.controlled_forward_ode(
                image_latents=image_latents, 
                latent_image_ids=latent_image_ids, 
                sigmas=sigmas,
                gamma=gamma, 
                null_prompt_embeds=inversion_prompt_embeds,
                null_pooled_prompt_embeds=inversion_pooled_prompt_embeds,
                null_text_ids=inversion_text_ids,
                timesteps=timesteps, 
                guidance=guidance, 
                height=height, 
                width=width,
                joint_attention_kwargs=joint_attention_kwargs,
                skip_T=skip_T,
                inv_compute_steps=inv_compute_steps,
                inv_adaptive_config=inv_adaptive_config,
                mask=mask,
            )
            _profile_timing_stop(current_for_profile, "inversion_sec", profile_start, device)
            
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)


        # 6. Denoising loop
        current = self.joint_attention_kwargs['current']
        old_phase = current.get('phase', None)
        current['phase'] = 'denoise'
        current['cache_dic'] = self.joint_attention_kwargs['cache_dic']
        current['denoise_reuse_noise'] = current['cache_dic'].get('denoise_reuse_noise', False)
        denoise_adaptive_config = normalize_denoise_adaptive_config(denoise_adaptive_config, len(timesteps))
        denoise_dce_trace_enabled = bool(current.get('denoise_dce_trace_enabled', False))
        if denoise_dce_trace_enabled:
            current['denoise_dce_trace'] = []
        denoise_latent_trace_enabled = bool(current.get('denoise_latent_trace_enabled', False))
        if denoise_latent_trace_enabled:
            current['denoise_latent_trace'] = []
        y_0 = image_latents.clone()
        latents_dtype = latents.dtype
        noise_pred = None
        last_refresh_step = None
        denoise_adaptive_anchors = None
        denoise_adaptive_next_anchor = None
        denoise_adaptive_log_weights = None
        if denoise_adaptive_config is not None:
            denoise_adaptive_anchors = []
            denoise_adaptive_next_anchor = denoise_adaptive_config["warmup_anchors"][0]
            if denoise_adaptive_config.get("policy") == "posterior":
                denoise_adaptive_log_weights = dict(denoise_adaptive_config["log_pi0"])
            current["denoise_adaptive_config"] = denoise_adaptive_config
            current["denoise_adaptive_anchors"] = denoise_adaptive_anchors
            current["denoise_adaptive_trace"] = []
            current["denoise_adaptive_next_anchor"] = denoise_adaptive_next_anchor
        denoise_profile_start = _profile_timing_start(current, device)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                current['step'] = i
                latents_before_step = latents

                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                t_i = 1 - t / 1000
                compute_noise = i % skip_T_fwd == 0 or i == len(timesteps) - 1
                if current.get('denoise_reuse_noise', False):
                    compute_noise = noise_pred is None or should_compute_denoise_noise(current)
                previous_noise_pred = noise_pred
                previous_refresh_step = last_refresh_step
                if compute_noise:
                    if self.interrupt:
                        continue
                    noise_pred = self.transformer(
                        hidden_states=latents,
                        timestep=timestep / 1000,
                        guidance=guidance,
                        pooled_projections=pooled_prompt_embeds,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        joint_attention_kwargs=self.joint_attention_kwargs,
                        return_dict=False,
                    )[0]
                    last_refresh_step = i
                    if denoise_adaptive_config is not None:
                        denoise_adaptive_anchors.append(i)
                        current["denoise_adaptive_anchors"] = denoise_adaptive_anchors
                        if i == denoise_adaptive_config["terminal_step"]:
                            denoise_adaptive_next_anchor = denoise_adaptive_config["terminal_step"]
                        elif len(denoise_adaptive_anchors) >= denoise_adaptive_config["budget"] - 1:
                            denoise_adaptive_next_anchor = denoise_adaptive_config["terminal_step"]
                        elif previous_noise_pred is not None:
                            evidence_region = denoise_adaptive_config.get("evidence_region", "mask")
                            online_evidence_metric = denoise_adaptive_config.get(
                                "online_evidence_metric",
                                f"noise_delta_{evidence_region}_l1",
                            )
                            noise_delta = _denoise_online_noise_delta_l1(
                                noise_pred,
                                previous_noise_pred,
                                mask,
                                evidence_region,
                            )
                            if denoise_adaptive_config.get("policy") == "posterior":
                                next_anchor, adaptive_info = choose_next_posterior_anchor(
                                    current=i,
                                    anchors=denoise_adaptive_anchors,
                                    inv_adaptive_config=denoise_adaptive_config,
                                    ice_case=noise_delta,
                                    log_weights=denoise_adaptive_log_weights,
                                )
                            elif denoise_adaptive_config.get("policy") == "risk_clock":
                                next_anchor, adaptive_info = choose_next_risk_clock_anchor(
                                    current=i,
                                    anchors=denoise_adaptive_anchors,
                                    inv_adaptive_config=denoise_adaptive_config,
                                    observed_interval_drift=noise_delta,
                                )
                            else:
                                next_anchor, adaptive_info = choose_next_adaptive_anchor(
                                    current=i,
                                    anchors=denoise_adaptive_anchors,
                                    inv_adaptive_config=denoise_adaptive_config,
                                    ice_case=noise_delta,
                                )
                            adaptive_info["anchor"] = int(i)
                            adaptive_info["previous_anchor"] = (
                                int(previous_refresh_step) if previous_refresh_step is not None else None
                            )
                            adaptive_info["anchors_so_far"] = [
                                int(anchor) for anchor in denoise_adaptive_anchors
                            ]
                            adaptive_info["evidence_metric"] = online_evidence_metric
                            adaptive_info["online_evidence"] = float(noise_delta)
                            current["denoise_adaptive_trace"].append(adaptive_info)
                            denoise_adaptive_next_anchor = next_anchor
                        else:
                            warmup_anchors = denoise_adaptive_config["warmup_anchors"]
                            warmup_index = warmup_anchors.index(i)
                            if warmup_index + 1 < len(warmup_anchors):
                                denoise_adaptive_next_anchor = warmup_anchors[warmup_index + 1]
                        current["denoise_adaptive_next_anchor"] = denoise_adaptive_next_anchor

                if denoise_dce_trace_enabled and noise_pred is not None:
                    with torch.no_grad():
                        oracle_noise_pred = noise_pred
                        if not compute_noise:
                            oracle_noise_pred = _denoise_dce_oracle_noise(
                                self,
                                latents_before_step,
                                timestep,
                                guidance,
                                pooled_prompt_embeds,
                                prompt_embeds,
                                text_ids,
                                latent_image_ids,
                                i,
                                len(timesteps),
                            )
                        compare_noise_pred = previous_noise_pred if compute_noise and previous_noise_pred is not None else noise_pred
                        anchor_step = previous_refresh_step if compute_noise and previous_noise_pred is not None else last_refresh_step
                        if compare_noise_pred is None:
                            compare_noise_pred = noise_pred
                            anchor_step = last_refresh_step
                        eta_t_trace = eta if use_rf_inversion and start_timestep <= i < stop_timestep else 0.0
                        model_output_oracle = _denoise_model_output_from_noise(
                            oracle_noise_pred,
                            latents_before_step,
                            y_0,
                            t_i,
                            eta_t_trace,
                            use_rf_inversion,
                        )
                        model_output_compare = _denoise_model_output_from_noise(
                            compare_noise_pred,
                            latents_before_step,
                            y_0,
                            t_i,
                            eta_t_trace,
                            use_rf_inversion,
                        )
                        model_output_used = _denoise_model_output_from_noise(
                            noise_pred,
                            latents_before_step,
                            y_0,
                            t_i,
                            eta_t_trace,
                            use_rf_inversion,
                        )
                        raw_diff = oracle_noise_pred - compare_noise_pred
                        eff_diff = model_output_oracle - model_output_compare
                        latent_oracle = _denoise_euler_preview(
                            self.scheduler,
                            model_output_oracle,
                            t,
                            latents_before_step,
                            latents_dtype,
                        )
                        latent_compare = _denoise_euler_preview(
                            self.scheduler,
                            model_output_compare,
                            t,
                            latents_before_step,
                            latents_dtype,
                        )
                        init_latents_trace = image_latents
                        if i < len(timesteps) - 1:
                            init_latents_trace = _denoise_scale_noise_after_preview_step(
                                self.scheduler,
                                t,
                                init_latents_trace,
                                noise,
                                latents_dtype,
                            )
                        if i < mask_timestep:
                            latent_oracle = (1 - mask) * init_latents_trace + mask * latent_oracle
                            latent_compare = (1 - mask) * init_latents_trace + mask * latent_compare
                        latent_diff = latent_oracle - latent_compare
                        row = {
                            "step": int(i),
                            "timestep": float(t.detach().float().item()),
                            "is_refresh": bool(compute_noise),
                            "anchor_step": int(anchor_step) if anchor_step is not None else None,
                            "previous_refresh_step": int(previous_refresh_step) if previous_refresh_step is not None else None,
                            "gap": int(i - anchor_step) if anchor_step is not None else None,
                            "eta_t": float(eta_t_trace),
                            "pre_stop": bool(i < stop_timestep),
                            "pre_mask": bool(i < mask_timestep),
                        }
                        if anchor_step is not None and i > anchor_step:
                            row["timestep_gap"] = float(
                                (timesteps[anchor_step].detach().float() - t.detach().float()).abs().item()
                            )
                        else:
                            row["timestep_gap"] = 0.0
                        _denoise_dce_add_metrics(row, "oracle_noise", oracle_noise_pred, mask)
                        _denoise_dce_add_metrics(row, "used_noise", noise_pred, mask)
                        _denoise_dce_add_metrics(row, "compare_noise", compare_noise_pred, mask)
                        _denoise_dce_add_metrics(row, "oracle_model", model_output_oracle, mask)
                        _denoise_dce_add_metrics(row, "used_model", model_output_used, mask)
                        _denoise_dce_add_metrics(row, "raw", raw_diff, mask)
                        _denoise_dce_add_metrics(row, "eff", eff_diff, mask)
                        _denoise_dce_add_metrics(row, "lat", latent_diff, mask)
                        current['denoise_dce_trace'].append(row)
                
                # rf_inversion applied
                if use_rf_inversion:
                    v_t_cond = (y_0 - latents) / (1 - t_i)
                    eta_t = eta if start_timestep <= i < stop_timestep else 0.0
                    v_hat_t = -canonical_denoising_prediction(noise_pred, v_t_cond, eta_t)
                else:
                    v_hat_t = -noise_pred

                _dump_pred_tensor(current, "denoise", i, noise_pred)
                if current.get("pred_tensor_trace_extended", False):
                    _dump_pred_tensor(current, "denoise", i, noise_pred, name="raw_noise_pred")
                    _dump_pred_tensor(current, "denoise", i, v_hat_t, name="v_hat_t")
                    _dump_pred_tensor(current, "denoise", i, -v_hat_t, name="scheduler_model_output")
                
                latents_before_solver = latents
                latents = self.scheduler.step(-v_hat_t, t, latents, return_dict=False)[0]
                latents_after_solver = latents
                if current.get("pred_tensor_trace_extended", False):
                    _dump_pred_tensor(
                        current,
                        "denoise",
                        i,
                        latents_after_solver.detach().float() - latents_before_solver.detach().float(),
                        name="solver_delta",
                    )
                # for 64 channel transformer only.
                init_latents_proper = image_latents
                init_mask = mask

                if i < len(timesteps) - 1:
                    noise_timestep = timesteps[i + 1]
                    init_latents_proper = self.scheduler.scale_noise(
                        init_latents_proper, torch.tensor([noise_timestep]), noise
                    )
                if i<mask_timestep:
                    latents = (1 - init_mask) * init_latents_proper + init_mask * latents
                if current.get("pred_tensor_trace_extended", False):
                    _dump_pred_tensor(
                        current,
                        "denoise",
                        i,
                        latents.detach().float() - latents_before_step.detach().float(),
                        name="actual_delta",
                    )

                if denoise_latent_trace_enabled:
                    with torch.no_grad():
                        solver_delta = latents_after_solver.detach().float() - latents_before_solver.detach().float()
                        actual_delta = latents.detach().float() - latents_before_step.detach().float()
                        row = {
                            "step": int(i),
                            "timestep": float(t.detach().float().item()),
                            "is_refresh": bool(compute_noise),
                            "anchor_step": int(last_refresh_step) if last_refresh_step is not None else None,
                            "previous_refresh_step": int(previous_refresh_step) if previous_refresh_step is not None else None,
                            "gap": int(i - last_refresh_step) if last_refresh_step is not None else None,
                            "eta_t": float(eta if use_rf_inversion and start_timestep <= i < stop_timestep else 0.0),
                            "pre_stop": bool(i < stop_timestep),
                            "pre_mask": bool(i < mask_timestep),
                        }
                        _denoise_dce_add_metrics(row, "solver_delta", solver_delta, mask)
                        _denoise_dce_add_metrics(row, "actual_delta", actual_delta, mask)
                        current['denoise_latent_trace'].append(row)

                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        # some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
                        latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()
        _profile_timing_stop(current, "denoise_sec", denoise_profile_start, device)
        current.pop('cache_dic', None)
        current.pop('denoise_reuse_noise', None)
        current.pop('denoise_adaptive_config', None)
        current.pop('denoise_adaptive_next_anchor', None)
        if old_phase is None:
            current.pop('phase', None)
        else:
            current['phase'] = old_phase
        

        if output_type == "latent":
            image = latents

        else:
            
            latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
            latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        return FluxPipelineOutput(images=image)
