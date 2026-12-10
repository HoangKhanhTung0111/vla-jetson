"""Choose bounded rank plans from reconstruction error, sensitivity and Orin timing."""

import argparse
import json
from math import ceil
from pathlib import Path

from vla_jetson.smolvla_assets import sha256


SAVINGS_STEP = 50_000


def allocate(options: dict, target: int, step: int = SAVINGS_STEP) -> tuple[dict, int]:
    """Minimum-cost rank assignment with a conservative, discretized savings target."""
    goal = min(ceil(target / step), sum(max(row["saved"] // step for row in rows) for rows in options.values()))
    states = {0: (0.0, 0, ())}
    for rows in options.values():
        next_states = {}
        for saved_bucket, (cost, negative_saved, chosen) in states.items():
            for row in rows:
                bucket = min(goal, saved_bucket + row["saved"] // step)
                option = (cost + row["score"], negative_saved - row["saved"], chosen + (row["rank"],))
                if bucket not in next_states or option < next_states[bucket]:
                    next_states[bucket] = option
        states = next_states
    return {name: rank for name, rank in zip(options, states[goal][2], strict=True) if rank}, goal * step


def estimate(row, hardware, label):
    n, k = row["shape"]
    return sum(count * hardware[f"{m}x{k}x{n}"][label]["p50_cuda_ms"]
               for m, count in row["row_counts"].items())


def candidate_rows(fit, hardware, sensitivities, *, fastest_only):
    result = {}
    for name, row in fit["layers"].items():
        dense = estimate(row, hardware, "dense")
        n, k = row["shape"]
        sensitivity = sensitivities[row["class"]]["sensitivity_weight"]
        options = [{"rank": 0, "saved": 0, "score": 0.0, "dense_ms": dense, "factor_ms": dense}]
        for rank in row["rank_options"]:
            key = str(rank)
            factor = estimate(row, hardware, key)
            if fastest_only and factor > dense:
                continue
            loss = row["residual"]["weighted"][key]
            cost = sensitivity * loss**2 + 0.05 * max(0.0, factor - dense)
            options.append({"rank": rank, "saved": n * k - rank * (n + k), "score": cost,
                            "dense_ms": dense, "factor_ms": factor, "weighted_error": loss,
                            "vanilla_error": row["residual"]["vanilla"][key], "sensitivity": sensitivity})
        result[name] = options
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.fit / "fit.json"
    fit, hardware, sensitivity = (json.loads(file.read_text(encoding="utf-8"))
                                  for file in (path, args.hardware, args.sensitivity))
    if not sha256(path) == hardware["fit_sha256"] == sensitivity["fit_sha256"]:
        raise ValueError("Rank search requires probe evidence from this factor fit")
    plans = {}
    receipts = {}
    for label, target_fraction, fast in (("target10", 0.1005, False), ("hardware", 0.02, True)):
        options = candidate_rows(fit, hardware["data"], sensitivity["data"]["sentinels"], fastest_only=fast)
        ranks, achieved_floor = allocate(options, ceil(fit["model_parameters"] * target_fraction))
        if not ranks:
            raise RuntimeError(f"No compressible rank assignments for {label}")
        plans[label] = ranks
        selected = {name: next(row for row in options[name] if row["rank"] == rank) for name, rank in ranks.items()}
        receipts[label] = {"target_fraction": target_fraction, "target_parameter_floor": achieved_floor,
                           "saved_parameters": sum(row["saved"] for row in selected.values()),
                           "predicted_dense_ms": sum(row["dense_ms"] for row in selected.values()),
                           "predicted_factor_ms": sum(row["factor_ms"] for row in selected.values()),
                           "exclude_slower_gemms": fast, "layers": selected}
        print(label, len(selected), receipts[label]["saved_parameters"], flush=True)
    for method in ("weighted", "vanilla"):
        manifest = args.fit / method / "spectra.json"
        spec = json.loads(manifest.read_text(encoding="utf-8"))
        if spec["plans"] and spec["plans"] != plans:
            raise ValueError("A different plan receipt already exists in the factor bundle")
        exported = json.dumps(spec | {"plans": plans}, indent=2, allow_nan=False)
        manifest.write_text(exported + "\n", encoding="utf-8")
    result = {"fit_sha256": sha256(path), "hardware_sha256": sha256(args.hardware),
              "sensitivity_sha256": sha256(args.sensitivity), "plans": receipts}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
