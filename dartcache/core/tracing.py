from __future__ import annotations

from pathlib import Path


def trace_enabled_for_case(
    trace_root: str | None,
    case_id: int | None,
    allowed_ids: set[int] | None,
) -> bool:
    return bool(trace_root and case_id is not None and (allowed_ids is None or int(case_id) in allowed_ids))


def dump_prediction_tensor(trace_root, case_id, phase, step, tensor, name="pred") -> Path | None:
    if not trace_root or case_id is None:
        return None
    import torch

    phase_dir = Path(trace_root) / "pred_tensors" / f"case_{int(case_id)}" / phase
    phase_dir.mkdir(parents=True, exist_ok=True)
    path = phase_dir / f"{name}_step_{int(step):02d}.pt"
    torch.save(tensor.detach().float().cpu().contiguous(), path)
    return path
