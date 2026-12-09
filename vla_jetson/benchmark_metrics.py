"""Summaries for chunk timing and aligned offline action error."""

from math import ceil, floor, fsum, isfinite, sqrt
from statistics import mean


def percentile(samples: list[float], q: float) -> float:
    if not samples or not 0 <= q <= 1:
        raise ValueError("Percentile needs samples and a probability in [0, 1]")
    ordered = sorted(samples)
    position = q * (len(ordered) - 1)
    lower = floor(position)
    return ordered[lower] + (ordered[ceil(position)] - ordered[lower]) * (position - lower)


def timing(samples_ms: list[float]) -> dict:
    return {
        "mean_ms": mean(samples_ms),
        "p50_ms": percentile(samples_ms, 0.50),
        "p95_ms": percentile(samples_ms, 0.95),
        "chunks_per_second": len(samples_ms) * 1000 / fsum(samples_ms),
    }


def action_error(predicted: list, target: list) -> dict:
    if not target or len(predicted) != len(target):
        raise ValueError("Action chunks must have the same nonempty horizon")
    deltas = []
    for actual_step, target_step in zip(predicted, target, strict=True):
        if not target_step or len(actual_step) != len(target_step):
            raise ValueError("Action steps must have the same nonempty joint dimensions")
        deltas.extend(a - b for a, b in zip(actual_step, target_step, strict=True))
    if not all(isfinite(delta) for delta in deltas):
        raise ValueError("Non-finite action or target")
    count = len(deltas)
    return {"mae": fsum(abs(delta) for delta in deltas) / count,
            "rmse": sqrt(fsum(delta * delta for delta in deltas) / count)}


def quality(trials: list[dict]) -> dict:
    targets = [row["target"] for row in trials]
    predictions = [row["prediction"] for row in trials]
    persistence = [[row["state"]] * len(row["target"]) for row in trials]
    return {
        name: {
            "first_action": action_error([chunk[0] for chunk in chunks], [chunk[0] for chunk in targets]),
            "full_chunk": action_error(
                [step for chunk in chunks for step in chunk], [step for chunk in targets for step in chunk],
            ),
        }
        for name, chunks in (("policy", predictions), ("hold_current_state", persistence))
    }
