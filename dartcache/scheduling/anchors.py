from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


def _finite(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _choose_unique_step(candidate: int, used: set[int], candidates: list[int]) -> int | None:
    if candidate in candidates and candidate not in used:
        return candidate
    for step in sorted(candidates, key=lambda item: (abs(item - candidate), item)):
        if step not in used:
            return step
    return None


def retention_anchors(
    phase: str,
    retention_step: int,
    terminal_step: int,
) -> list[int]:
    n = max(0, int(retention_step))
    terminal_step = int(terminal_step)
    if n == 0:
        return []
    if phase == "inversion":
        start = max(1, terminal_step - n)
        return list(range(start, terminal_step))
    return list(range(1, min(n + 1, terminal_step)))

def uniform_schedule_forced(
    budget: int,
    terminal_step: int,
    forced: Iterable[int] | None = None,
    anchor_terminal_step: int | None = None,
) -> list[int]:
    anchor_terminal_step = int(
        terminal_step if anchor_terminal_step is None else anchor_terminal_step
    )
    forced = sorted(
        {0, anchor_terminal_step}
        if forced is None
        else {int(step) for step in forced}
    )
    invalid = [step for step in forced if step < 0 or step > anchor_terminal_step]
    if invalid:
        raise ValueError(
            f"Forced anchors outside anchor range [0, {anchor_terminal_step}]: {invalid}"
        )
    if budget < max(2, len(forced)):
        raise ValueError(f"budget={budget} is smaller than required anchors={forced}")
    if budget > anchor_terminal_step + 1:
        raise ValueError(
            f"budget={budget} exceeds available anchors={anchor_terminal_step + 1}"
        )
    if budget == len(forced):
        return forced

    raw = [
        int(round(index * anchor_terminal_step / (budget - 1)))
        for index in range(budget)
    ]
    used = set(forced)
    anchors = list(forced)
    candidates = [
        step for step in range(anchor_terminal_step + 1)
        if step not in used
    ]
    for step in raw:
        if len(anchors) >= budget:
            break
        selected = _choose_unique_step(
            min(max(step, 0), anchor_terminal_step),
            used,
            candidates,
        )
        if selected is not None:
            anchors.append(selected)
            used.add(selected)
    for step in candidates:
        if len(anchors) >= budget:
            break
        if step not in used:
            anchors.append(step)
            used.add(step)
    return sorted(anchors)


def risk_quantile_schedule(
    scores_by_step: Mapping[int, float] | Sequence[float],
    budget: int,
    terminal_step: int,
    forced: Iterable[int] | None = None,
    anchor_terminal_step: int | None = None,
) -> list[int]:
    anchor_terminal_step = int(
        terminal_step if anchor_terminal_step is None else anchor_terminal_step
    )
    forced = sorted(
        {0, anchor_terminal_step}
        if forced is None
        else {int(step) for step in forced}
    )
    invalid = [step for step in forced if step < 0 or step > anchor_terminal_step]
    if invalid:
        raise ValueError(
            f"Forced anchors outside anchor range [0, {anchor_terminal_step}]: {invalid}"
        )
    if budget < max(2, len(forced)):
        raise ValueError(f"budget={budget} is smaller than required anchors={forced}")
    if budget > anchor_terminal_step + 1:
        raise ValueError(
            f"budget={budget} exceeds available anchors={anchor_terminal_step + 1}"
        )

    if isinstance(scores_by_step, Mapping):
        score = lambda step: max(_finite(scores_by_step.get(step)) or 0.0, 0.0)
    else:
        values = list(scores_by_step)
        score = lambda step: (
            max(_finite(values[step - 1]) or 0.0, 0.0)
            if 1 <= step <= len(values)
            else 0.0
        )
    candidates = [
        step for step in range(anchor_terminal_step + 1)
        if step not in forced
    ]
    weights = {step: score(step) for step in candidates}
    total = sum(weights.values())
    used = set(forced)
    chosen: list[int] = []
    need = budget - len(forced)
    if total > 0.0:
        cumulative = []
        running = 0.0
        for step in candidates:
            running += weights[step]
            cumulative.append((step, running))
        for index in range(1, need + 1):
            target = total * index / (need + 1)
            candidate = cumulative[-1][0]
            for step, value in cumulative:
                if value >= target:
                    candidate = step
                    break
            selected = _choose_unique_step(candidate, used, candidates)
            if selected is not None:
                used.add(selected)
                chosen.append(selected)
    if len(chosen) < need:
        for step, _ in sorted(weights.items(), key=lambda item: (-item[1], item[0])):
            if step not in used:
                used.add(step)
                chosen.append(step)
                if len(chosen) == need:
                    break
    return sorted([*forced, *chosen[:need]])


def interval_risk_masses(
    anchors: Sequence[int],
    scores_by_step: Mapping[int, float] | Sequence[float],
    horizon_step: int | None = None,
) -> list[float]:
    if isinstance(scores_by_step, Mapping):
        score = lambda step: float(scores_by_step.get(step, 0.0))
    else:
        values = list(scores_by_step)
        score = lambda step: float(values[step - 1])
    masses = [
        sum(score(step) for step in range(start + 1, end + 1))
        for start, end in zip(anchors[:-1], anchors[1:])
    ]
    if horizon_step is not None and anchors and anchors[-1] < int(horizon_step):
        masses.append(
            sum(score(step) for step in range(anchors[-1] + 1, int(horizon_step) + 1))
        )
    return masses


def schedule_phi(
    anchors: Sequence[int],
    scores_by_step: Mapping[int, float] | Sequence[float],
    horizon_step: int | None = None,
) -> float:
    return sum(
        value * value
        for value in interval_risk_masses(
            anchors,
            scores_by_step,
            horizon_step=horizon_step,
        )
    )


def schedule_stats(
    phase: str,
    budget: int,
    schedule_type: str,
    anchors: Sequence[int],
    scores_by_step: Mapping[int, float],
) -> dict:
    horizon_step = max(scores_by_step)
    masses = interval_risk_masses(
        anchors,
        scores_by_step,
        horizon_step=horizon_step,
    )
    total = sum(masses)
    mean = total / max(len(masses), 1)
    variance = sum((value - mean) ** 2 for value in masses) / max(len(masses), 1)
    interval_pairs = list(zip(anchors[:-1], anchors[1:]))
    if anchors and anchors[-1] < horizon_step:
        interval_pairs.append((anchors[-1], horizon_step))
    return {
        "phase": phase,
        "budget": budget,
        "schedule_type": schedule_type,
        "anchors": ",".join(str(step) for step in anchors),
        "intervals": ",".join(f"{start}-{end}" for start, end in interval_pairs),
        "num_calls": len(anchors),
        "num_intervals": len(masses),
        "max_stride": max((end - start for start, end in interval_pairs), default=0),
        "horizon_step": horizon_step,
        "tail_interval_included": bool(anchors and anchors[-1] < horizon_step),
        "interval_risk_sum_total": total,
        "interval_risk_sum_mean": mean,
        "interval_risk_sum_std": math.sqrt(variance),
        "interval_risk_sum_max": max(masses) if masses else 0.0,
        "interval_risk_sum_min": min(masses) if masses else 0.0,
        "phi_sq_interval_mass": sum(value * value for value in masses),
    }


def add_marginal_gain(rows: list[dict]) -> None:
    by_key: dict[tuple[str, str], dict[int, dict]] = {}
    for row in rows:
        by_key.setdefault((row["phase"], row["schedule_type"]), {})[
            int(row["budget"])
        ] = row
    for budget_map in by_key.values():
        for budget, row in budget_map.items():
            next_row = budget_map.get(budget + 1)
            row["marginal_gain_to_next_budget"] = (
                ""
                if next_row is None
                else float(row["phi_sq_interval_mass"])
                - float(next_row["phi_sq_interval_mass"])
            )


def build_stage_rows(
    risk_rows: Sequence[Mapping],
    budgets: Iterable[int],
    forced_by_phase: Mapping[str, Iterable[int]] | None = None,
    anchor_terminal_by_phase: Mapping[str, int] | None = None,
) -> list[dict]:
    forced_by_phase = forced_by_phase or {}
    anchor_terminal_by_phase = anchor_terminal_by_phase or {}
    by_phase: dict[str, dict[int, float]] = {}
    for row in risk_rows:
        by_phase.setdefault(str(row["phase"]), {})[int(row["step"])] = float(
            row["score_smooth"]
        )
    rows = []
    for phase, scores in by_phase.items():
        terminal_step = max(scores)
        anchor_terminal_step = int(
            anchor_terminal_by_phase.get(phase, terminal_step)
        )
        forced = tuple(forced_by_phase.get(phase, []))
        for budget in budgets:
            if budget < max(2, len(forced)) or budget > anchor_terminal_step + 1:
                continue
            for schedule_type in ("risk_quantile", "uniform"):
                if schedule_type == "risk_quantile":
                    anchors = risk_quantile_schedule(
                        scores,
                        budget,
                        terminal_step,
                        forced=forced,
                        anchor_terminal_step=anchor_terminal_step,
                    )
                else:
                    anchors = uniform_schedule_forced(
                        budget,
                        terminal_step,
                        forced=forced,
                        anchor_terminal_step=anchor_terminal_step,
                    )
                rows.append(
                    schedule_stats(
                        phase,
                        budget,
                        schedule_type,
                        anchors,
                        scores,
                    )
                )
    add_marginal_gain(rows)
    return rows


def choose_allocations(
    stage_rows: Sequence[Mapping],
    total_budgets: Iterable[int],
    schedule_type: str,
    min_stage_budget: int,
) -> tuple[list[dict], list[dict]]:
    lookup = {
        (row["phase"], int(row["budget"])): row
        for row in stage_rows
        if row["schedule_type"] == schedule_type
    }
    inv_budgets = sorted(budget for phase, budget in lookup if phase == "inversion")
    den_budgets = sorted(budget for phase, budget in lookup if phase == "denoising")
    best_rows = []
    grid_rows = []
    for total_budget in total_budgets:
        candidates = []
        for inv_budget in inv_budgets:
            den_budget = total_budget - inv_budget
            if inv_budget < min_stage_budget or den_budget < min_stage_budget:
                continue
            if den_budget not in den_budgets:
                continue
            inv_row = lookup[("inversion", inv_budget)]
            den_row = lookup[("denoising", den_budget)]
            row = {
                "total_budget": total_budget,
                "inv_budget": inv_budget,
                "den_budget": den_budget,
                "schedule_type": schedule_type,
                "phi_inv": float(inv_row["phi_sq_interval_mass"]),
                "phi_den": float(den_row["phi_sq_interval_mass"]),
                "phi_total": float(inv_row["phi_sq_interval_mass"])
                + float(den_row["phi_sq_interval_mass"]),
                "inv_max_interval_risk": inv_row["interval_risk_sum_max"],
                "den_max_interval_risk": den_row["interval_risk_sum_max"],
                "inv_anchors": inv_row["anchors"],
                "den_anchors": den_row["anchors"],
                "inv_terminal_step": int(str(inv_row["anchors"]).split(",")[-1]),
                "den_terminal_step": int(str(den_row["anchors"]).split(",")[-1]),
                "inv_horizon_step": int(
                    inv_row.get("horizon_step", str(inv_row["anchors"]).split(",")[-1])
                ),
                "den_horizon_step": int(
                    den_row.get("horizon_step", str(den_row["anchors"]).split(",")[-1])
                ),
            }
            candidates.append(row)
            grid_rows.append(row)
        if candidates:
            best = min(
                candidates,
                key=lambda item: (
                    item["phi_total"],
                    abs(item["inv_budget"] - item["den_budget"]),
                ),
            )
            best_rows.append({**best, "num_candidate_splits": len(candidates)})
    return best_rows, grid_rows
