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


def quality(trials: list[dict], dimensions: list[str] | None = None) -> dict:
    targets = [row["target"] for row in trials]
    predictions = [row["prediction"] for row in trials]
    persistence = [[row["state"]] * len(row["target"]) for row in trials]
    result = {}
    for name, chunks in (("policy", predictions), ("hold_current_state", persistence)):
        scores = {}
        for scope, length in (("first_action", 1), ("full_chunk", None)):
            actual = [step for chunk in chunks for step in chunk[:length]]
            expected = [step for chunk in targets for step in chunk[:length]]
            scores[scope] = action_error(actual, expected)
            if dimensions is not None:
                if len(dimensions) != len(expected[0]) or len(set(dimensions)) != len(dimensions):
                    raise ValueError("Action names must uniquely identify every dimension")
                scores[scope + "_by_dimension"] = {
                    joint: action_error([[step[index]] for step in actual], [[step[index]] for step in expected])
                    for index, joint in enumerate(dimensions)
                }
        result[name] = scores
    return result


def rail_energy(samples: list[dict], duration_ms: float, chunks: int) -> dict:
    readings = [(s["elapsed_ms"], s["vdd_in_mw"]) for s in samples if s["vdd_in_mw"] is not None]
    if len(readings) < 2 or duration_ms <= 0 or chunks < 1:
        raise ValueError("Energy requires at least two power readings in a nonempty measured window")
    if not all(0 <= t <= duration_ms and isfinite(p) and p >= 0 for t, p in readings):
        raise ValueError("Power samples must be finite, nonnegative and inside the measured window")
    if any(t1 <= t0 for (t0, _), (t1, _) in zip(readings, readings[1:])):
        raise ValueError("Power timestamps must increase strictly")
    points = [(0, readings[0][1]), *readings, (duration_ms, readings[-1][1])]
    segments = [(t1 - t0, (p0 + p1) / 2) for (t0, p0), (t1, p1) in zip(points, points[1:])]
    joules = fsum(width * power for width, power in segments) / 1_000_000
    return {
        "estimated_board_joules": joules,
        "estimated_joules_per_chunk": joules / chunks,
        "interior_coverage_fraction": (readings[-1][0] - readings[0][0]) / duration_ms,
        "max_gap_ms": max(width for width, _ in segments),
    }
