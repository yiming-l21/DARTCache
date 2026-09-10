from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ProtocolConfig:
    version: str
    split_seed: int = 0
    calibration_fraction: float = 0.10


def case_id_sequence(items: list[dict]) -> list[int]:
    ids = [int(item.get("case_id", item.get("global_index", index))) for index, item in enumerate(items)]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset case IDs must be unique.")
    return ids


def filter_items_by_case_ids(items: list[dict], case_ids: list[int], limit: int = 0) -> list[dict]:
    allowed = {int(case_id) for case_id in case_ids}
    selected = [
        item
        for index, item in enumerate(items)
        if int(item.get("case_id", item.get("global_index", index))) in allowed
    ]
    return selected[:limit] if limit > 0 else selected


def evaluation_limit(total_limit: int, calibration_fraction: float = 0.10) -> int:
    if total_limit <= 0:
        return 0
    return max(0, total_limit - max(1, math.ceil(calibration_fraction * total_limit)))


def split_case_ids(case_ids: list[int], config: ProtocolConfig) -> tuple[list[int], list[int]]:
    calibration_size = max(1, math.ceil(config.calibration_fraction * len(case_ids)))
    permutation = np.random.default_rng(seed=config.split_seed).permutation(
        np.asarray(case_ids, dtype=np.int64)
    )
    calibration_ids = sorted(int(case_id) for case_id in permutation[:calibration_size])
    calibration_set = set(calibration_ids)
    evaluation_ids = [case_id for case_id in case_ids if case_id not in calibration_set]
    assert calibration_set.isdisjoint(evaluation_ids)
    assert calibration_set | set(evaluation_ids) == set(case_ids)
    return calibration_ids, evaluation_ids


def prepare_protocol(
    protocol_path: str | Path,
    datasets: dict[str, list[int]],
    config: ProtocolConfig,
) -> dict:
    protocol_path = Path(protocol_path)
    normalized = {name: [int(case_id) for case_id in case_ids] for name, case_ids in datasets.items()}
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        expected = {
            "protocol_version": config.version,
            "split_seed": config.split_seed,
            "calibration_fraction": config.calibration_fraction,
        }
        mismatches = {key: (protocol.get(key), value) for key, value in expected.items() if protocol.get(key) != value}
        if mismatches:
            raise RuntimeError(f"Stale protocol metadata in {protocol_path}: {mismatches}")
    else:
        protocol = {
            "protocol_version": config.version,
            "split_seed": config.split_seed,
            "calibration_fraction": config.calibration_fraction,
            "datasets": {},
        }

    for dataset, all_ids in normalized.items():
        existing = protocol.get("datasets", {}).get(dataset, {}).get("all_ids")
        if existing is not None and existing != all_ids:
            raise RuntimeError(
                f"Dataset case IDs differ from existing protocol for {dataset}; refusing to re-split: {protocol_path}"
            )
        if existing is None:
            calibration_ids, evaluation_ids = split_case_ids(all_ids, config)
            protocol.setdefault("datasets", {})[dataset] = {
                "all_ids": all_ids,
                "calibration_ids": calibration_ids,
                "evaluation_ids": evaluation_ids,
            }

    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return protocol


def load_protocol_dataset(
    protocol_path: str | Path,
    dataset: str,
    *,
    expected_version: str | None = None,
) -> dict:
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    if expected_version is not None and protocol.get("protocol_version") != expected_version:
        raise RuntimeError(f"Unsupported protocol: {protocol_path}")
    entry = protocol.get("datasets", {}).get(dataset)
    if entry is None:
        raise RuntimeError(f"Dataset {dataset!r} is absent from protocol: {protocol_path}")
    all_ids = [int(value) for value in entry["all_ids"]]
    calibration_ids = [int(value) for value in entry["calibration_ids"]]
    evaluation_ids = [int(value) for value in entry["evaluation_ids"]]
    assert set(calibration_ids).isdisjoint(evaluation_ids)
    assert set(calibration_ids) | set(evaluation_ids) == set(all_ids)
    return {
        "all_ids": all_ids,
        "calibration_ids": calibration_ids,
        "evaluation_ids": evaluation_ids,
    }
