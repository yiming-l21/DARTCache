from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Generic, TypeVar


Prediction = TypeVar("Prediction")

__all__ = ["StaticPredictionCache", "normalize_compute_steps"]


def normalize_compute_steps(
    compute_steps: Iterable[int] | None,
    num_steps: int,
    *,
    phase: str,
) -> tuple[int, ...] | None:
    if num_steps <= 0:
        raise ValueError(f"{phase} must contain at least one step.")
    if compute_steps is None:
        return None

    normalized = tuple(sorted({int(step) for step in compute_steps}))
    if not normalized:
        raise ValueError(f"{phase} compute steps cannot be empty.")
    invalid = [step for step in normalized if step < 0 or step >= num_steps]
    if invalid:
        raise ValueError(
            f"{phase} compute steps contain invalid indices {invalid}; "
            f"valid range is [0, {num_steps - 1}]."
        )
    if normalized[0] != 0:
        raise ValueError(f"{phase} compute steps must include step 0.")
    return normalized


class StaticPredictionCache(Generic[Prediction]):
    def __init__(
        self,
        compute_steps: Iterable[int] | None,
        num_steps: int,
        *,
        phase: str,
    ):
        self.phase = phase
        self.num_steps = int(num_steps)
        self.compute_steps = normalize_compute_steps(
            compute_steps,
            self.num_steps,
            phase=phase,
        )
        self._prediction: Prediction | None = None
        self.fresh_steps: list[int] = []
        self.reuse_steps: list[int] = []

    @property
    def enabled(self) -> bool:
        return self.compute_steps is not None

    def get(self, step: int, compute: Callable[[], Prediction]) -> Prediction:
        if step < 0 or step >= self.num_steps:
            raise ValueError(
                f"{self.phase} step {step} is outside [0, {self.num_steps - 1}]."
            )
        should_compute = (
            self.compute_steps is None
            or step in self.compute_steps
            or self._prediction is None
        )
        if should_compute:
            self._prediction = compute()
            self.fresh_steps.append(step)
        else:
            self.reuse_steps.append(step)
        return self._prediction

    def stats(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "num_steps": self.num_steps,
            "configured_compute_steps": (
                None if self.compute_steps is None else list(self.compute_steps)
            ),
            "fresh_steps": list(self.fresh_steps),
            "reuse_steps": list(self.reuse_steps),
            "transformer_calls": len(self.fresh_steps),
        }
