from __future__ import annotations

import csv
import copy
import json
from pathlib import Path
from typing import Any

from dartcache.methods.rf_inversion.config import ARTIFACT_METADATA


def parse_anchor_csv(text: str) -> list[int]:
    return [int(item) for item in str(text).replace(" ", ",").split(",") if item.strip()]


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def load_allocation(
    calibration_dir: str | Path,
    total_budget: int = 20,
    schedule_type: str = "risk_quantile",
    expected_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    calibration_dir = Path(calibration_dir)
    metadata_path = calibration_dir / "metadata.json"
    metadata = read_json(metadata_path)
    expected_metadata = ARTIFACT_METADATA if expected_metadata is None else expected_metadata
    mismatches = {
        key: (metadata.get(key), expected)
        for key, expected in expected_metadata.items()
        if metadata.get(key) != expected
    }
    if mismatches:
        raise RuntimeError(f"Stale or incompatible DARTCache calibration metadata: {mismatches}")
    path = calibration_dir / "allocation_by_total_budget.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if int(row["total_budget"]) == int(total_budget) and row.get("schedule_type") == schedule_type:
            inv_anchors = parse_anchor_csv(row["inv_anchors"])
            den_anchors = parse_anchor_csv(row["den_anchors"])
            if len(inv_anchors) + len(den_anchors) != int(total_budget):
                raise ValueError(f"Allocation does not account for exactly {total_budget} fresh evaluations: {path}")
            for anchors in (inv_anchors, den_anchors):
                if anchors != sorted(set(anchors)) or not anchors or anchors[0] != 0:
                    raise ValueError(f"Invalid cumulative-variation quantile anchors: {anchors}")
            if inv_anchors[-1] != int(row["inv_terminal_step"]):
                raise ValueError(f"Inversion schedule omits its terminal prediction: {inv_anchors}")
            if den_anchors[-1] != int(row["den_terminal_step"]):
                raise ValueError(f"Denoising schedule omits its terminal prediction: {den_anchors}")
            return {
                **row,
                "total_budget": int(row["total_budget"]),
                "inv_budget": int(row["inv_budget"]),
                "den_budget": int(row["den_budget"]),
                "inv_anchors": inv_anchors,
                "den_anchors": den_anchors,
                "inv_terminal_step": int(row["inv_terminal_step"]),
                "den_terminal_step": int(row["den_terminal_step"]),
                "inv_horizon_step": int(row.get("inv_horizon_step") or row["inv_terminal_step"]),
                "den_horizon_step": int(row.get("den_horizon_step") or row["den_terminal_step"]),
            }
    raise ValueError(f"No allocation total_budget={total_budget}, schedule_type={schedule_type} in {path}")


def build_dartcache_config(
    base_config: str | Path,
    calibration_dir: str | Path,
    method: str,
    total_budget: int = 20,
    schedule_type: str = "risk_quantile",
) -> dict[str, Any]:
    """Build an RF-Inversion backend parameter config for DARTCache."""
    data = copy.deepcopy(read_json(base_config))
    if len(data.get("params", [])) != 1:
        raise ValueError(f"Expected exactly one param in {base_config}")

    allocation = load_allocation(calibration_dir, total_budget=total_budget, schedule_type=schedule_type)
    inv_anchors = list(allocation["inv_anchors"])
    den_anchors = list(allocation["den_anchors"])

    param = data["params"][0]
    param["inv_skip"] = 3
    param["inv_compute_steps"] = inv_anchors
    param["phase_full_steps"] = {"inversion": inv_anchors, "denoise": den_anchors}
    param["phase_compute_steps"] = {"inversion": inv_anchors, "denoise": den_anchors}
    param["phase_num_steps"] = {
        "inversion": int(allocation["inv_terminal_step"]) + 1,
        "denoise": int(allocation["den_terminal_step"]) + 1,
    }
    param["denoise_reuse_noise"] = True

    if method in {"static", "dartcache_static"}:
        param["cache_type"] = "ours_predefine"
        param.pop("inv_adaptive_config", None)
        param.pop("denoise_adaptive_config", None)
    else:
        raise ValueError("method must be static")

    param["offline_budget_allocation"] = {
        "source": str(Path(calibration_dir) / "allocation_by_total_budget.csv"),
        "total_budget": allocation["total_budget"],
        "inv_budget": allocation["inv_budget"],
        "den_budget": allocation["den_budget"],
        "schedule_type": allocation["schedule_type"],
        "inv_anchors": inv_anchors,
        "den_anchors": den_anchors,
        "inv_terminal_step": allocation["inv_terminal_step"],
        "den_terminal_step": allocation["den_terminal_step"],
        "inv_horizon_step": allocation.get("inv_horizon_step"),
        "den_horizon_step": allocation.get("den_horizon_step"),
    }
    param["baseline_note"] = f"DARTCache {method}: dual-stage calibrated temporal prediction reuse."
    return data
