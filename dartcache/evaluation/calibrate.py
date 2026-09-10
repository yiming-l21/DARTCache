#!/usr/bin/env python3
import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dartcache.core.protocol import load_protocol_dataset  # noqa: E402
from dartcache.methods.ot_rf.config import (  # noqa: E402
    ARTIFACT_METADATA as OT_RF_ARTIFACT_METADATA,
    PROTOCOL_CONFIG as OT_RF_PROTOCOL_CONFIG,
    TRACE_ARTIFACT_METADATA as OT_RF_TRACE_ARTIFACT_METADATA,
)
from dartcache.methods.rf_inversion.config import (  # noqa: E402
    ARTIFACT_METADATA as RF_ARTIFACT_METADATA,
    DEN_TERMINAL_STEP as RF_DEN_TERMINAL_STEP,
    INV_TERMINAL_STEP as RF_INV_TERMINAL_STEP,
    PROTOCOL_CONFIG as RF_PROTOCOL_CONFIG,
    RETENTION_STEP as RF_RETENTION_STEP,
    TRACE_ARTIFACT_METADATA as RF_TRACE_ARTIFACT_METADATA,
)
from dartcache.scheduling.anchors import (  # noqa: E402
    build_stage_rows,
    retention_anchors,
    choose_allocations,
    interval_risk_masses as interval_masses,
    risk_quantile_schedule,
    schedule_stats,
    uniform_schedule_forced,
)
DEFAULT_TRACE_ROOT = ROOT / "outputs" / "full_traces"
DEFAULT_BUDGETS = "8,9,10,11,12,14,16,18,20,22,24,28,32,36,40"
PRED_METRICS = [
    "raw_mask_l1",
]
INV_ICE_METRICS = [
    "velocity_delta_l1",
]
ALL_METRICS = [*PRED_METRICS, *INV_ICE_METRICS]


def parse_ints(text):
    return [int(item) for item in str(text).replace(" ", ",").split(",") if item.strip()]


def tail_anchors(terminal_step, count):
    count = max(0, int(count))
    if count <= 0:
        return []
    start = max(0, int(terminal_step) - count + 1)
    return list(range(start, int(terminal_step) + 1))


def phase_forced_anchors(explicit, terminal_step, tail_count=0, retention_step=0, retention_phase=None, force_start=True, force_terminal=True):
    anchors = {*parse_ints(explicit), *tail_anchors(terminal_step, tail_count)}
    if retention_step and retention_phase:
        anchors.update(retention_anchors(retention_phase, retention_step, terminal_step))
    if force_start:
        anchors.add(0)
    if force_terminal:
        anchors.add(int(terminal_step))
    invalid = [step for step in anchors if step < 0 or step > int(terminal_step)]
    if invalid:
        raise ValueError(f"Forced anchors outside [0, {terminal_step}]: {invalid}")
    return sorted(anchors)


def finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def quantile(values, q):
    values = sorted(value for value in values if value is not None and math.isfinite(value))
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    pos = q * (len(values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def summarize(values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    if not values:
        return {
            "n": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "p75": float("nan"),
            "p90": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    mean = sum(values) / len(values)
    var = sum((value - mean) ** 2 for value in values) / len(values)
    return {
        "n": len(values),
        "mean": mean,
        "median": quantile(values, 0.5),
        "p75": quantile(values, 0.75),
        "p90": quantile(values, 0.90),
        "std": math.sqrt(var),
        "min": min(values),
        "max": max(values),
    }


def write_csv(path, rows, fieldnames=None, delimiter=","):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path


def mask_weight(metadata, token_count):
    edit_mask_indices = metadata.get("edit_mask_indices")
    if edit_mask_indices is not None:
        width = int(metadata["width"])
        height = int(metadata["height"])
        scaled_width = width // 16
        scaled_height = height // 16
        if scaled_width * scaled_height == token_count:
            weight = torch.zeros(1, token_count)
            indices = [
                int(index)
                for index in edit_mask_indices
                if 0 <= int(index) < token_count
            ]
            if indices:
                weight[0, indices] = 1.0
                return weight
    mask_path = resolve_path(metadata["mask_image"])
    width = int(metadata["width"])
    height = int(metadata["height"])
    scaled_width = width // 16
    scaled_height = height // 16
    if scaled_width * scaled_height != token_count:
        side = int(round(math.sqrt(token_count)))
        if side * side != token_count:
            return torch.ones(1, token_count)
        scaled_width = side
        scaled_height = side
    mask = Image.open(mask_path).convert("L").resize((scaled_width, scaled_height), Image.NEAREST)
    array = np.array(mask)
    weight = torch.from_numpy((array > 0).astype("float32")).reshape(1, -1)
    if weight.sum().item() <= 0:
        return torch.ones(1, token_count)
    return weight


def weighted_l1(diff, weight=None):
    diff = diff.detach().float()
    if weight is None:
        return float(diff.abs().mean().item())
    weight = weight.detach().float()
    while weight.ndim < diff.ndim:
        weight = weight.unsqueeze(-1)
    weight = weight.expand_as(diff)
    return float((diff.abs() * weight).sum().div(weight.sum().clamp_min(1.0)).item())


def metric_row(case_id, phase, step, previous, current, weight):
    diff = current - previous
    return {
        "case_id": int(case_id),
        "phase": phase,
        "stale_step": int(step),
        "prev_step": int(step - 1),
        "raw_mask_l1": weighted_l1(diff, weight),
    }


def load_phase_tensors(case_dir, phase, num_steps):
    phase_dir = case_dir / phase
    return [torch_load(phase_dir / f"pred_step_{step:02d}.pt") for step in range(num_steps)]


def collect_inversion_ice_rows(trace_root, limit=None):
    pred_root = trace_root / "pred_tensors"
    case_dirs = sorted(pred_root.glob("case_*"), key=lambda path: int(path.name.split("_")[-1]))
    if limit is not None and limit > 0:
        case_dirs = case_dirs[:limit]
    rows = []
    for index, case_dir in enumerate(case_dirs, start=1):
        case_id = int(case_dir.name.split("_")[-1])
        ice_path = case_dir / "inv_ice_trace.json"
        if not ice_path.is_file():
            raise FileNotFoundError(f"Missing inversion ICE trace: {ice_path}")
        payload = load_json(ice_path)
        for item in payload.get("trace", []):
            rows.append(
                {
                    "case_id": case_id,
                    "phase": "inversion",
                    "stale_step": int(item["step"]),
                    "prev_step": int(item["prev_step"]),
                    "velocity_delta_l1": finite(item.get("velocity_delta_l1")),
                }
            )
        if index % 100 == 0 or index == len(case_dirs):
            print(f"[CALIB] loaded inversion ICE cases={index}/{len(case_dirs)} rows={len(rows)}", flush=True)
    return rows


def collect_trial_rows(trace_root, limit=None):
    pred_root = trace_root / "pred_tensors"
    case_dirs = sorted(pred_root.glob("case_*"), key=lambda path: int(path.name.split("_")[-1]))
    if limit is not None and limit > 0:
        case_dirs = case_dirs[:limit]
    rows = []
    for index, case_dir in enumerate(case_dirs, start=1):
        case_id = int(case_dir.name.split("_")[-1])
        metadata = load_json(case_dir / "metadata.json")
        num_steps = int(metadata["num_inference_steps"])
        sample = torch_load(case_dir / "denoise" / "pred_step_00.pt")
        weight = mask_weight(metadata, sample.shape[1])
        phase = "denoise"
        phase_name = "denoising"
        tensors = load_phase_tensors(case_dir, phase, num_steps)
        for step in range(1, num_steps):
            rows.append(metric_row(case_id, phase_name, step, tensors[step - 1], tensors[step], weight))
        if index % 50 == 0 or index == len(case_dirs):
            print(f"[CALIB] loaded cases={index}/{len(case_dirs)} rows={len(rows)}", flush=True)
    return rows, len(case_dirs)


def smooth_series(values_by_step, terminal_step, window, start_step=1):
    if window <= 0:
        return dict(values_by_step)
    result = {}
    for step in range(start_step, terminal_step + 1):
        weighted = []
        for other in range(max(start_step, step - window), min(terminal_step, step + window) + 1):
            value = finite(values_by_step.get(other))
            if value is None:
                continue
            weight = window + 1 - abs(step - other)
            weighted.append((value, weight))
        if not weighted:
            result[step] = float("nan")
        else:
            result[step] = sum(value * weight for value, weight in weighted) / sum(weight for _, weight in weighted)
    return result


def build_summary_rows(trial_rows, smooth_window):
    grouped = {}
    for row in trial_rows:
        metrics = INV_ICE_METRICS if row["phase"] == "inversion" else PRED_METRICS
        for metric in metrics:
            grouped.setdefault((row["phase"], int(row["stale_step"]), metric), []).append(finite(row.get(metric)))
    summary_rows = []
    by_metric_stat = {}
    for (phase, step, metric), values in sorted(grouped.items()):
        item = {
            "phase": phase,
            "stale_step": step,
            "metric": metric,
            **summarize(values),
        }
        summary_rows.append(item)
        by_metric_stat.setdefault((phase, metric, "mean"), {})[step] = item["mean"]
        by_metric_stat.setdefault((phase, metric, "median"), {})[step] = item["median"]

    smooth_lookup = {}
    for (phase, metric, stat), values_by_step in by_metric_stat.items():
        terminal_step = max(values_by_step)
        smooth_lookup[(phase, metric, f"{stat}_smooth")] = smooth_series(values_by_step, terminal_step, smooth_window)

    for row in summary_rows:
        phase = row["phase"]
        metric = row["metric"]
        step = int(row["stale_step"])
        row["mean_smooth"] = smooth_lookup[(phase, metric, "mean_smooth")][step]
        row["median_smooth"] = smooth_lookup[(phase, metric, "median_smooth")][step]
    return summary_rows


def score_lookup(summary_rows, phase, metric, aggregate):
    rows = [row for row in summary_rows if row["phase"] == phase and row["metric"] == metric]
    if not rows:
        raise ValueError(f"No summary rows for phase={phase} metric={metric}")
    return {int(row["stale_step"]): max(finite(row[aggregate]) or 0.0, 0.0) for row in rows}


def validate_artifact_metadata(payload, *, source, expected=None):
    expected = RF_ARTIFACT_METADATA if expected is None else expected
    mismatches = {
        key: (payload.get(key), expected_value)
        for key, expected_value in expected.items()
        if payload.get(key) != expected_value
    }
    if mismatches:
        raise RuntimeError(f"Stale or incompatible RF-Inversion artifact metadata in {source}: {mismatches}")


def build_risk_rows(summary_rows, inv_metric, den_metric, aggregate, smooth_window, inv_terminal_step, den_terminal_step):
    rows = []
    for phase, metric, terminal_step in (
        ("inversion", inv_metric, inv_terminal_step),
        ("denoising", den_metric, den_terminal_step),
    ):
        rows_for_phase = [row for row in summary_rows if row["phase"] == phase and row["metric"] == metric]
        for row in sorted(rows_for_phase, key=lambda item: int(item["stale_step"])):
            if int(row["stale_step"]) > terminal_step:
                continue
            rows.append(
                {
                    "phase": phase,
                    "step": int(row["stale_step"]),
                    "score_raw": finite(row[aggregate.replace("_smooth", "")]) if aggregate.endswith("_smooth") else finite(row[aggregate]),
                    "score_smooth": finite(row[aggregate]) or 0.0,
                    "metric": metric,
                    "aggregate": aggregate,
                    "smooth": smooth_window,
                    "area_normalized": False,
                }
            )
    return rows


def normalize_risk_rows_by_phase(risk_rows):
    totals = {}
    for row in risk_rows:
        phase = row["phase"]
        totals.setdefault(phase, {"score_raw": 0.0, "score_smooth": 0.0})
        totals[phase]["score_raw"] += max(float(row.get("score_raw") or 0.0), 0.0)
        totals[phase]["score_smooth"] += max(float(row.get("score_smooth") or 0.0), 0.0)

    normalized = []
    for row in risk_rows:
        phase = row["phase"]
        raw_total = max(totals[phase]["score_raw"], 1e-12)
        smooth_total = max(totals[phase]["score_smooth"], 1e-12)
        normalized.append(
            {
                **row,
                "score_raw": max(float(row.get("score_raw") or 0.0), 0.0) / raw_total,
                "score_smooth": max(float(row.get("score_smooth") or 0.0), 0.0) / smooth_total,
                "area_normalized": True,
            }
        )
    return normalized
def write_report(output_dir, args, num_cases, best_rows, risk_rows):
    inv_anchor_terminal_step = args.inv_terminal_step if args.inv_anchor_terminal_step is None else args.inv_anchor_terminal_step
    den_anchor_terminal_step = args.den_terminal_step if args.den_anchor_terminal_step is None else args.den_anchor_terminal_step
    inv_forced = phase_forced_anchors(
        args.inv_forced_anchors,
        inv_anchor_terminal_step,
        args.inv_force_tail_count,
        retention_step=args.inv_retention_step,
        retention_phase="inversion",
        force_start=not args.no_inv_force_start,
        force_terminal=not args.no_inv_force_terminal,
    )
    denoise_forced = phase_forced_anchors(
        args.denoise_forced_anchors,
        den_anchor_terminal_step,
        retention_step=args.denoise_retention_step,
        retention_phase="denoising",
        force_start=not args.no_denoise_force_start,
        force_terminal=not args.no_denoise_force_terminal,
    )
    lines = [
        "# DARTCache Method Calibration",
        "",
        f"- trace root: `{args.trace_root}`",
        f"- num cases: `{num_cases}`",
        f"- inversion allocation metric: `{args.inv_risk_metric}`",
        f"- denoising allocation metric: `{args.den_risk_metric}`",
        f"- allocation aggregate: `{args.aggregate}`",
        f"- smooth window: `{args.smooth_window}`",
        f"- allocation normalization: `{args.allocation_normalization}`",
        f"- budget schedule type: `{args.schedule_type}`",
        f"- inversion risk horizon / anchor max: `{args.inv_terminal_step}` / `{inv_anchor_terminal_step}`",
        f"- denoising risk horizon / anchor max: `{args.den_terminal_step}` / `{den_anchor_terminal_step}`",
        f"- inversion retention step: `{args.inv_retention_step}`",
        f"- denoise retention step: `{args.denoise_retention_step}`",
        f"- inversion forced anchors for main quantile schedules: `{inv_forced}`",
        f"- inversion forced tail count: `{args.inv_force_tail_count}`",
        f"- denoise forced anchors for main quantile schedules: `{denoise_forced}`",
        "- inversion prior source: controller-aware velocity delta from `inv_ice_trace.json` on the full trace",
        "- main denoise prior source: adjacent `noise_pred[t] - noise_pred[t-1]` drift from the full trace",
        "",
        "## Selected Allocations",
        "",
        "| total budget | inversion budget | denoising budget | objective |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in best_rows:
        lines.append(
            f"| {row['total_budget']} | {row['inv_budget']} | "
            f"{row['den_budget']} | {float(row['phi_total']):.6g} |"
        )
    lines += ["", "## Top Risk Steps", ""]
    lines += ["| phase | step | score | metric |", "| --- | --- | --- | --- |"]
    for phase in ("inversion", "denoising"):
        phase_rows = sorted([row for row in risk_rows if row["phase"] == phase], key=lambda row: float(row["score_smooth"]), reverse=True)[:8]
        for row in phase_rows:
            lines.append(f"| {phase} | {row['step']} | {float(row['score_smooth']):.6g} | {row['metric']} |")
    lines += [
        "",
        "## Files",
        "",
        "- `trial_metrics.csv`: per-case denoise adjacent prediction drift metrics.",
        "- `inversion_ice_metrics.csv`: per-case inversion velocity-delta metrics.",
        "- `summary_by_step.csv`: aggregated drift metrics for all phases and metrics.",
        "- `risk_step_scores.csv`: raw per-phase risk curve used by schedule construction.",
        "- `allocation_risk_step_scores.csv`: risk curve used for cross-stage budget allocation.",
        "- `stage_budget_risk.csv`: per-stage schedules by budget.",
        "- `allocation_by_total_budget.csv`: best dual-stage split for each total budget.",
        "- `allocation_candidate_grid.csv`: all feasible splits evaluated by the objective.",
    ]
    (output_dir / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--host", choices=["rf_inversion", "ot_rf"], default="rf_inversion")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol-path", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--inv-risk-metric", default="velocity_delta_l1", choices=ALL_METRICS)
    parser.add_argument("--den-risk-metric", default="raw_mask_l1", choices=ALL_METRICS)
    parser.add_argument("--aggregate", default="median_smooth", choices=["mean", "median", "mean_smooth", "median_smooth"])
    parser.add_argument("--smooth-window", type=int, default=1)
    parser.add_argument("--inv-terminal-step", type=int, default=RF_INV_TERMINAL_STEP)
    parser.add_argument("--den-terminal-step", type=int, default=RF_DEN_TERMINAL_STEP)
    parser.add_argument("--inv-anchor-terminal-step", type=int, default=RF_INV_TERMINAL_STEP)
    parser.add_argument("--den-anchor-terminal-step", type=int, default=RF_DEN_TERMINAL_STEP)
    parser.add_argument("--inv-retention-step", type=int, default=RF_RETENTION_STEP["inversion"])
    parser.add_argument("--denoise-retention-step", type=int, default=RF_RETENTION_STEP["denoising"])
    parser.add_argument("--inv-forced-anchors", default="")
    parser.add_argument("--no-inv-force-start", action="store_true")
    inv_terminal_group = parser.add_mutually_exclusive_group()
    inv_terminal_group.add_argument("--inv-force-terminal", dest="no_inv_force_terminal", action="store_false")
    inv_terminal_group.add_argument("--no-inv-force-terminal", dest="no_inv_force_terminal", action="store_true")
    parser.add_argument("--inv-force-tail-count", type=int, default=0)
    parser.add_argument("--denoise-forced-anchors", default="")
    parser.add_argument("--no-denoise-force-start", action="store_true")
    denoise_terminal_group = parser.add_mutually_exclusive_group()
    denoise_terminal_group.add_argument("--denoise-force-terminal", dest="no_denoise_force_terminal", action="store_false")
    denoise_terminal_group.add_argument("--no-denoise-force-terminal", dest="no_denoise_force_terminal", action="store_true")
    parser.set_defaults(no_inv_force_terminal=False, no_denoise_force_terminal=False)
    parser.add_argument("--budgets", default="3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27")
    parser.add_argument("--total-budgets", default="16,20")
    parser.add_argument("--min-stage-budget", type=int, default=2)
    parser.add_argument("--schedule-type", choices=["risk_quantile", "uniform"], default="risk_quantile")
    parser.add_argument("--allocation-normalization", choices=["none", "per_stage_area"], default="none")
    args = parser.parse_args()
    host_config = {
        "rf_inversion": (
            RF_PROTOCOL_CONFIG,
            RF_ARTIFACT_METADATA,
            RF_TRACE_ARTIFACT_METADATA,
        ),
        "ot_rf": (
            OT_RF_PROTOCOL_CONFIG,
            OT_RF_ARTIFACT_METADATA,
            OT_RF_TRACE_ARTIFACT_METADATA,
        ),
    }
    protocol_config, artifact_metadata, trace_artifact_metadata = host_config[args.host]

    args.trace_root = args.trace_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.protocol_path = args.protocol_path.expanduser().resolve()
    protocol_entry = load_protocol_dataset(
        args.protocol_path,
        args.dataset,
        expected_version=protocol_config.version,
    )
    expected_ids = sorted(int(case_id) for case_id in protocol_entry["calibration_ids"])
    trace_manifest = load_json(args.trace_root / "manifest.json")
    validate_artifact_metadata(
        trace_manifest,
        source=args.trace_root / "manifest.json",
        expected=trace_artifact_metadata,
    )
    observed_ids = sorted(
        int(path.name.split("_")[-1])
        for path in (args.trace_root / "pred_tensors").glob("case_*")
    )
    if observed_ids != expected_ids:
        raise RuntimeError(f"Trace calibration IDs do not match protocol: {args.trace_root}")
    metadata_path = args.output_dir / "metadata.json"
    if metadata_path.is_file():
        validate_artifact_metadata(
            load_json(metadata_path),
            source=metadata_path,
            expected=artifact_metadata,
        )
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError(f"Calibration directory contains unversioned stale artifacts: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    denoise_trial_rows, num_cases = collect_trial_rows(args.trace_root, limit=args.limit if args.limit > 0 else None)
    inversion_ice_rows = collect_inversion_ice_rows(args.trace_root, limit=args.limit if args.limit > 0 else None)
    trial_rows = [*inversion_ice_rows, *denoise_trial_rows]
    summary_rows = build_summary_rows(trial_rows, args.smooth_window)
    risk_rows = build_risk_rows(
        summary_rows,
        inv_metric=args.inv_risk_metric,
        den_metric=args.den_risk_metric,
        aggregate=args.aggregate,
        smooth_window=args.smooth_window,
        inv_terminal_step=args.inv_terminal_step,
        den_terminal_step=args.den_terminal_step,
    )
    if args.allocation_normalization == "per_stage_area":
        allocation_risk_rows = normalize_risk_rows_by_phase(risk_rows)
    else:
        allocation_risk_rows = list(risk_rows)
    budgets = parse_ints(args.budgets)
    total_budgets = parse_ints(args.total_budgets)
    inv_anchor_terminal_step = args.inv_terminal_step if args.inv_anchor_terminal_step is None else args.inv_anchor_terminal_step
    den_anchor_terminal_step = args.den_terminal_step if args.den_anchor_terminal_step is None else args.den_anchor_terminal_step
    inv_forced = phase_forced_anchors(
        args.inv_forced_anchors,
        inv_anchor_terminal_step,
        args.inv_force_tail_count,
        retention_step=args.inv_retention_step,
        retention_phase="inversion",
        force_start=not args.no_inv_force_start,
        force_terminal=not args.no_inv_force_terminal,
    )
    denoise_forced = phase_forced_anchors(
        args.denoise_forced_anchors,
        den_anchor_terminal_step,
        retention_step=args.denoise_retention_step,
        retention_phase="denoising",
        force_start=not args.no_denoise_force_start,
        force_terminal=not args.no_denoise_force_terminal,
    )
    stage_rows = build_stage_rows(
        allocation_risk_rows,
        budgets,
        forced_by_phase={
            "inversion": inv_forced,
            "denoising": denoise_forced,
        },
        anchor_terminal_by_phase={
            "inversion": inv_anchor_terminal_step,
            "denoising": den_anchor_terminal_step,
        },
    )
    best_rows, grid_rows = choose_allocations(stage_rows, total_budgets, args.schedule_type, args.min_stage_budget)
    write_csv(args.output_dir / "trial_metrics.csv", denoise_trial_rows)
    write_csv(args.output_dir / "inversion_ice_metrics.csv", inversion_ice_rows)
    write_csv(args.output_dir / "summary_by_step.csv", summary_rows)
    write_csv(args.output_dir / "risk_step_scores.csv", risk_rows)
    write_csv(args.output_dir / "allocation_risk_step_scores.csv", allocation_risk_rows)
    write_csv(args.output_dir / "stage_budget_risk.csv", stage_rows)
    write_csv(args.output_dir / "allocation_by_total_budget.csv", best_rows)
    write_csv(args.output_dir / "allocation_candidate_grid.csv", grid_rows)
    write_json(
        args.output_dir / "metadata.json",
        {
            **artifact_metadata,
            "dataset": args.dataset,
            "protocol_path": str(args.protocol_path),
            "calibration_ids": expected_ids,
            "trace_root": str(args.trace_root),
            "num_cases": num_cases,
            "risk_definition": {
                "inversion": "controller-aware velocity delta without step-size weighting",
                "denoising": "adjacent prediction drift: pred_step_t - pred_step_{t-1}",
            },
            "budget_allocation_normalization": args.allocation_normalization,
            "inv_risk_metric": args.inv_risk_metric,
            "den_risk_metric": args.den_risk_metric,
            "aggregate": args.aggregate,
            "smooth_window": args.smooth_window,
            "inv_terminal_step": args.inv_terminal_step,
            "den_terminal_step": args.den_terminal_step,
            "inv_anchor_terminal_step": inv_anchor_terminal_step,
            "den_anchor_terminal_step": den_anchor_terminal_step,
            "inv_retention_step": args.inv_retention_step,
            "denoise_retention_step": args.denoise_retention_step,
            "inv_forced_anchors": inv_forced,
            "inv_force_start": not args.no_inv_force_start,
            "inv_force_terminal": not args.no_inv_force_terminal,
            "inv_force_tail_count": args.inv_force_tail_count,
            "denoise_forced_anchors": denoise_forced,
            "denoise_force_start": not args.no_denoise_force_start,
            "denoise_force_terminal": not args.no_denoise_force_terminal,
            "budgets": budgets,
            "total_budgets": total_budgets,
            "min_stage_budget": args.min_stage_budget,
            "schedule_type": args.schedule_type,
            "source_manifest": str(args.trace_root / "manifest.json"),
        },
    )
    write_report(args.output_dir, args, num_cases, best_rows, risk_rows)
    print(f"[CALIB] wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
