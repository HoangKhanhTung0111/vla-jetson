"""Allowlist comparable, published LIBERO measurements for both browser views."""

import json
from pathlib import Path
import re

from .libero_assets import MODEL, REVISION, WEIGHTS_SHA
from .playground import OBJECT_TASKS


DATA = Path(__file__).resolve().parents[1] / "docs" / "data"
CHECKPOINT = {"model": MODEL, "revision": REVISION, "checkpoint_sha256": WEIGHTS_SHA}
COMPARABLE = ("torch", "trt-fp16", "trt-graph-five", "selective-graph-five")
METRICS = ("label", "latency_ms", "p95_ms", "board_ram_mib", "gpu_active_bytes",
           "checkpoint_bytes", "engine_bytes", "deployable_bytes", "energy_j_per_chunk",
           "task_successes", "task_episodes")


def performance(data=DATA):
    source = json.loads((data / "phase65-final.json").read_text(encoding="utf-8"))
    if source["checkpoint"] != CHECKPOINT or source["status"] != "held-out-evaluation":
        raise ValueError("Expected the pinned matched Jetson benchmark")
    by_id = {row["id"]: row for row in source["rows"]}
    rows = []
    for name in COMPARABLE:
        row = by_id[name]
        if (row["timed_chunks"], row["independent_rounds"], row["verified_memory_rounds"], row["task_episodes"]) != (36, 3, 2, 4):
            raise ValueError(f"Inconsistent Phase 6.5 comparison protocol for {name}")
        rows.append({"id": name, **{key: row[key] for key in METRICS}})
    return rows


def object_quality(receipt):
    protocol = receipt["protocol"]
    states = list(range(10))
    if (receipt["checkpoint"] != CHECKPOINT or (protocol["suite"], protocol["horizon"], protocol["step_cap"],
                                               protocol["seed_start"], protocol["init_states"])
            != ("libero_object", 10, 280, 42, states)):
        raise ValueError("Expected the matched 100-episode LIBERO-Object audit")
    wanted = {(task, state) for task in range(len(OBJECT_TASKS)) for state in states}
    seen = set()
    rows = [{"task": name, "reference_successes": 0, "speed_successes": 0, "episodes": len(states)}
            for _, name in OBJECT_TASKS]
    for episode in receipt["episodes"]:
        task, state = episode["task"], episode["state"]
        if (task, state) not in wanted or (task, state) in seen:
            raise ValueError("Missing or repeated initial state for a LIBERO-Object task")
        seen.add((task, state))
        prompt = f"pick up the {OBJECT_TASKS[task][1]} and place it in the basket"
        if (episode["seed"] != 42 + state or episode["prompt"] != prompt
                or not re.fullmatch(r"[0-9a-f]{64}", episode["initial_sha256"])):
            raise ValueError("Unexpected initial observation or instruction in LIBERO-Object audit")
        for arm in ("reference", "speed"):
            success, steps = episode[f"{arm}_success"], episode[f"{arm}_steps"]
            if type(success) is not bool or type(steps) is not int or not 1 <= steps <= 280:
                raise ValueError("Invalid LIBERO-Object episode outcome")
            rows[task][f"{arm}_successes"] += success
    if seen != wanted:
        raise ValueError("Incomplete matched LIBERO-Object audit")
    totals = {key: sum(row[key] for row in rows) for key in ("reference_successes", "speed_successes", "episodes")}
    return {"rows": rows, "totals": totals}


def benchmark_data(data=DATA):
    receipt = json.loads((data / "libero-object-100.json").read_text(encoding="utf-8"))
    return {"runtime": performance(data), "object_quality": object_quality(receipt)}
