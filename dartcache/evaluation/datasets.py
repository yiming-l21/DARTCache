from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def numeric_key(path: Path) -> tuple[int, str]:
    return (int(path.stem), path.name) if path.stem.isdigit() else (10**9, path.name)


def image_paths(root: Path) -> list[Path]:
    flat = sorted(root.glob("*.png"), key=numeric_key)
    if flat:
        return flat
    nested: list[Path] = []
    for shard_dir in sorted(root.glob("shard*"), key=lambda path: int(path.name.replace("shard", ""))):
        nested.extend(sorted(shard_dir.glob("*.png"), key=numeric_key))
    return nested


def infer_config_dir(image_root: Path) -> Path | None:
    candidates = [
        image_root.parent / "configs" / "shards",
        image_root.parent.parent / "configs" / "shards",
    ]
    for candidate in candidates:
        if candidate.is_dir() and list(candidate.glob("*_shard*.json")):
            return candidate
    return None


def _case_id(item: dict[str, Any], fallback: int) -> int:
    return int(item.get("case_id", item.get("global_index", fallback)))


def case_image_map(image_root: Path, config_dir: Path | None = None) -> dict[int, Path]:
    image_root = Path(image_root)
    if config_dir is None:
        config_dir = infer_config_dir(image_root)
    if config_dir is None:
        return {}

    result: dict[int, Path] = {}
    offset = 0
    shard_configs = sorted(
        Path(config_dir).glob("*_shard*.json"),
        key=lambda path: int(path.stem.rsplit("shard", 1)[-1]),
    )
    for shard_config in shard_configs:
        shard_id = int(shard_config.stem.rsplit("shard", 1)[-1])
        items = load_json(shard_config)["imgs"]
        shard_dir = image_root / f"shard{shard_id}"
        shard_paths = sorted(shard_dir.glob("*.png"), key=numeric_key) if shard_dir.is_dir() else []

        if shard_paths:
            paths = shard_paths
        else:
            flat_paths = sorted(image_root.glob("*.png"), key=numeric_key)
            paths = flat_paths[offset : offset + len(items)]
        if len(paths) != len(items):
            raise ValueError(
                f"Image/config count mismatch for {image_root} and {shard_config}: "
                f"images={len(paths)} items={len(items)}"
            )
        for local_index, (item, image_path) in enumerate(zip(items, paths)):
            result[_case_id(item, offset + local_index)] = image_path
        offset += len(items)
    return result


def ordered_case_paths(
    image_root: Path,
    items: list[dict[str, Any]],
    config_dir: Path | None = None,
) -> tuple[list[Path], bool]:
    mapping = case_image_map(image_root, config_dir=config_dir)
    if mapping:
        paths: list[Path] = []
        missing: list[int] = []
        for index, item in enumerate(items):
            case_id = _case_id(item, index)
            path = mapping.get(case_id)
            if path is None:
                missing.append(case_id)
            else:
                paths.append(path)
        if missing:
            preview = ", ".join(str(case_id) for case_id in missing[:20])
            raise ValueError(f"Missing case ids in image map for {image_root}: {preview}")
        return paths, True
    return image_paths(image_root), False
