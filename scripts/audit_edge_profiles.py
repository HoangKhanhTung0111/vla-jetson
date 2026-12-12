"""Recheck Phase 6.5 allocation evidence and reproduce its deployment selection."""

import argparse
import json
from pathlib import Path

from scripts.analyze_phase65 import DEPLOYMENT, frontier, profiles
from scripts.audit_phase65_memory import audit


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(root, published):
    rows = {}
    for run in sorted((root / "memory").glob("round-*/*/cuda-allocation.json")):
        name = run.parent.name
        record = audit(run.parent.parent / f"{name}.sqlite")
        if record != load(run):
            raise ValueError(f"Allocation replay changed for {run.parent}")
        benchmark = load(run.parent / "benchmark.json")["memory_stages"]["stages"]
        stages = record["stages"]
        startup = max(stages[key]["peak_active_bytes"] for key in ("checkpoint_load", "engine_load", "warmup"))
        steady = stages["steady_state"]["peak_active_bytes"]
        reserve = benchmark["steady_state"]["end_snapshot"]["torch_reserved_bytes"]
        if steady < reserve:
            raise ValueError(f"Steady-state coverage is less than the PyTorch reserve for {run.parent}")
        rows.setdefault(name, []).append({"round": run.parent.parent.name, "startup_bytes": startup,
                                          "steady_bytes": steady, "steady_end_torch_reserved_bytes": reserve})
    candidates = [row for row in published["rows"] if row["quality_pass"] is True]
    recommended = profiles(candidates, DEPLOYMENT)
    ids = [row["id"] for row in frontier(candidates, DEPLOYMENT)]
    if recommended != published["profiles"] or ids != published["frontier"]:
        raise ValueError("The published deployment frontier or profile choices changed")
    if set(rows) != {row["id"] for row in published["rows"]}:
        raise ValueError("The set of memory traces does not cover all published variants")
    for result in published["rows"]:
        rounds = rows[result["id"]]
        if (len(rounds), max(r["startup_bytes"] for r in rounds), max(r["steady_bytes"] for r in rounds)) != (
                result["verified_memory_rounds"], result["startup_gpu_active_bytes"], result["gpu_active_bytes"]):
            raise ValueError(f"Archive and public memory differ for {result['id']}")
    return {"frontier": ids, "profiles": recommended, "memory_rounds": rows,
            "traces_replayed": sum(map(len, rows.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts/phase65"))
    parser.add_argument("--published", type=Path, default=Path("docs/data/phase65-final.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.archive, load(args.published))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
