"""Rank measured LIBERO configurations and retain incomplete objectives explicitly."""

import argparse
import csv
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median

from scripts.audit_phase6 import FIRST_ACTION_LIMIT, FULL_CHUNK_LIMIT
from scripts.benchmark_phase65 import BY_KEY, VARIANTS, unique_bytes
from scripts.compare_phase6_rollouts import inspect
from scripts.evaluate_phase6 import ADDITIONAL_CASES
from vla_jetson.benchmark_metrics import action_error, timing
from vla_jetson.libero_assets import FILES, MODEL, REVISION, WEIGHTS_SHA


REFERENCE_BENCHMARKS = {
    "torch": "bench-torch-fp16", "torch-static": "bench-torch-static",
    "trt-fp16": "bench-trt-fp16", "trt-selective": "bench-trt-selective",
    "trt-maximum": "bench-trt-maximum", "trt-graph": "bench-trt-graph-expert", "trt-five": "bench-trt-five",
}
ENGINEERING = ("latency_ms", "board_ram_mib", "gpu_active_bytes", "deployable_bytes", "energy_j_per_chunk")
DEPLOYMENT = (*ENGINEERING, "task_failure_rate")
IDENTITY = {"model": MODEL, "revision": REVISION, "checkpoint_sha256": WEIGHTS_SHA}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def has_objectives(row, objectives):
    return all(isinstance(row.get(key), (int, float)) and isfinite(row[key]) for key in objectives)


def frontier(rows, objectives):
    measured = [row for row in rows if has_objectives(row, objectives)]
    return [row for row in measured if not any(
        all(other[key] <= row[key] for key in objectives) and any(other[key] < row[key] for key in objectives)
        for other in measured
    )]


def profiles(rows, objectives):
    candidates = frontier([row for row in rows if row["quality_pass"] is True], objectives)
    if not candidates:
        return {}
    low = {key: min(row[key] for row in candidates) for key in objectives}
    span = {key: max(row[key] for row in candidates) - low[key] for key in objectives}

    def balanced(row):
        regret = [(row[key] - low[key]) / span[key] for key in objectives if span[key] > 0]
        return (max(regret, default=0), sum(regret), row["latency_ms"], row["id"])

    def rank(row, keys):
        return (*[row[key] for key in keys], row["id"])

    return {"speed-first": min(candidates, key=lambda r: rank(r, ("latency_ms", "energy_j_per_chunk")))["id"],
            "memory-first": min(candidates, key=lambda r: rank(r, ("board_ram_mib", "gpu_active_bytes",
                                                                   "deployable_bytes", "latency_ms")))["id"],
            "balanced": min(candidates, key=balanced)["id"]}


def record(variant):
    return {"id": variant.key, "label": variant.label, "denoising_steps": variant.steps,
            "expert_graph": variant.graph, "runtime": variant.runtime, "quality_pass": None}


def wilson(success, total):
    z = 1.959963984540054
    p = success / total
    divisor = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / divisor
    half = z * sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / divisor
    return [max(0, center - half), min(1, center + half)]


def with_rollouts(row, episodes):
    successes = sum(episode["success"] for episode in episodes)
    count = len(episodes)
    steps = sum(episode["steps"] for episode in episodes)
    seconds = sum(episode["service_seconds"] for episode in episodes)
    row.update(task_successes=successes, task_episodes=count, task_failure_rate=1 - successes / count,
               task_success_wilson=wilson(successes, count), closed_loop_steps_per_s=steps / seconds,
               closed_loop_j_per_step=sum(episode["board_energy_joules"] for episode in episodes) / steps,
               closed_loop_peak_board_ram_mib=max(episode["peak_ram_mib"] for episode in episodes))


def historical(phase6, assets):
    audit = load(phase6 / "audit.json")["benchmarks"]
    closed = load(phase6 / "closed-comparison.json")["cases"]
    rows = []
    support = [assets / "model" / name for name in FILES] + list((assets / "backbone").glob("*"))
    for mode in VARIANTS:
        name = REFERENCE_BENCHMARKS.get(mode.key)
        if name is None:
            continue
        value = audit[name]
        row = record(mode)
        engine_bytes = manifest_bytes = 0
        if mode.engine:
            manifest = phase6 / "jetson-evidence" / mode.engine / "engines.json"
            spec = load(manifest)
            engine_bytes = sum({item["engine_sha256"]: item["plan_bytes"] for item in spec["components"].values()}.values())
            manifest_bytes = manifest.stat().st_size
        row.update(latency_ms=value["inference"]["mean_ms"], p95_ms=value["inference"]["p95_ms"],
                   board_ram_mib=value["peak_ram_mib"], engine_bytes=engine_bytes,
                   deployable_bytes=unique_bytes([assets / "model/model.safetensors", *support]) + engine_bytes + manifest_bytes,
                   energy_j_per_chunk=value["board_energy_estimate"]["estimated_joules_per_chunk"],
                   chunk_mae=value.get("chunk_mae", 0), worst_first_action_mae=value.get("worst_first_action_mae", 0),
                   quality_pass=value.get("validation_gate", True), timed_chunks=value["chunks"], independent_rounds=1,
                   gpu_active_bytes=None, startup_board_ram_mib=None, startup_gpu_active_bytes=None)
        episodes = [episode for case in closed for episode in case
                    if (episode["runtime"], episode["denoising_steps"]) == (mode.runtime, mode.steps)]
        if episodes:
            with_rollouts(row, episodes)
        rows.append(row)
    return {"status": "phase6-reference", "checkpoint": IDENTITY, "rows": rows, "profiles": {},
            "memory_axis": "board_ram_mib", "objectives": list(DEPLOYMENT)}


def measured_run(path, mode, expected_warmups, expected_power):
    saved = load(path)
    backend = saved["backend"]
    if (backend["weights_sha256"] != WEIGHTS_SHA or saved["repeat"] != 1 or saved["warmups"] != expected_warmups
            or (backend.get("runtime", "torch"), backend["denoising_steps"]) != (mode.runtime, mode.steps)
            or backend["power_mode"].strip().splitlines()[-1] != str(expected_power)):
        raise ValueError(f"Experiment identity changed for {path}")
    return saved


def memory_fields(root, mode, warmups, power):
    receipt = root / "memory/receipt.json"
    if not receipt.exists():
        return {}
    order = load(receipt)["order"]
    folders = [root / f"memory/round-{index}" / mode.key for index, group in enumerate(order) if mode.key in group]
    captures = {}
    for folder in folders:
        if (path := folder / "benchmark.json").exists():
            captures[folder] = measured_run(path, mode, warmups, power)["memory_stages"]["stages"]
    if not captures:
        return {}
    stage_names = next(iter(captures.values())).keys()
    sampled = {name: max((stages[name]["sampled_peak_board_ram_mib"] for stages in captures.values()
                          if stages[name]["sampled_peak_board_ram_mib"] is not None), default=None)
               for name in stage_names}
    startup = [sampled[name] for name in ("checkpoint_load", "engine_load", "warmup") if sampled[name] is not None]
    result = {"memory_stage_board_ram_mib": sampled, "startup_board_ram_mib": max(startup, default=None)}
    traces = []
    for folder, board in captures.items():
        if (path := folder / "cuda-allocation.json").exists():
            peak = {name: value["peak_active_bytes"] for name, value in load(path)["stages"].items()}
            reserve = board["steady_state"]["end_snapshot"]["torch_reserved_bytes"]
            if peak["steady_state"] < reserve:
                raise ValueError(f"{mode.key}: CUDA trace covers less than the PyTorch allocator reserve")
            traces.append(peak)
    if traces:
        gpu = {name: max(peak[name] for peak in traces) for name in stage_names}
        result |= {"memory_stage_gpu_bytes": gpu, "gpu_active_bytes": gpu["steady_state"],
                   "startup_gpu_active_bytes": max(gpu[name] for name in ("checkpoint_load", "engine_load", "warmup")),
                   "verified_memory_rounds": len(traces)}
    return result


def measured(root, closed_root):
    receipt = load(root / "timing/receipt.json")
    warmups, mode_index = receipt["warmups"], receipt["power_mode_index"]
    order = receipt["order"]
    base = load(root / "timing/round-0/torch/benchmark.json")["measurements"]
    expected = [(row["sha256"], row["noise_sha256"]) for row in base]
    rows = []
    paired = {}
    for variant in VARIANTS:
        key = variant.key
        scheduled = [f"round-{index}/{key}" for index, group in enumerate(order) if key in group]
        failures = {tag: receipt.get("errors", {})[tag] for tag in scheduled if tag in receipt.get("errors", {})}
        runs = [measured_run(path, variant, warmups, mode_index) for tag in scheduled if tag not in failures
                if (path := root / "timing" / tag / "benchmark.json").exists()]
        row = record(variant)
        if scheduled:
            row |= receipt["storage"][key]
        row.update(scheduled_rounds=len(scheduled), observed_rounds=len(runs) + len(failures), timing_errors=failures)
        if not runs:
            if failures:
                rows.append(row)
            continue
        samples = []
        for run in runs:
            batch = run["measurements"]
            if [(row["sha256"], row["noise_sha256"]) for row in batch] != expected:
                raise ValueError(f"{key}: validation observations or noise differ")
            if key == "torch" and any(item["actions"] != original["actions"] for item, original in zip(batch, base, strict=True)):
                raise ValueError("The repeated PyTorch controls produced different actions")
            samples.extend(batch)
        chunk = mean(action_error(item["actions"], base[index % len(base)]["actions"])["mae"]
                     for index, item in enumerate(samples))
        first = max(action_error(item["actions"][:1], base[index % len(base)]["actions"][:1])["mae"]
                    for index, item in enumerate(samples))
        energies = [run["resources"]["board_energy_estimate"]["estimated_board_joules"] for run in runs]
        latencies = [run["inference"]["mean_ms"] for run in runs]
        ram = max(sample["ram_used_mib"] for run in runs for sample in run["resources"]["tegrastats"]
                  if sample["ram_used_mib"] is not None)
        row |= memory_fields(root, variant, warmups, mode_index)
        row.update(latency_ms=median(latencies), p95_ms=timing([entry["inference_ms"] for entry in samples])["p95_ms"],
                   round_mean_range_ms=[min(latencies), max(latencies)], board_ram_mib=ram,
                   energy_j_per_chunk=sum(energies) / len(samples), chunk_mae=chunk, worst_first_action_mae=first,
                   quality_pass=None if failures else chunk <= FULL_CHUNK_LIMIT and first <= FIRST_ACTION_LIMIT,
                   timed_chunks=len(samples), independent_rounds=len(runs))
        if closed_root and (closed_root / key).is_dir():
            episodes = [inspect(closed_root / key / f"{suite}-{initial}-{seed}-h4")
                        for suite, initial, seed in ADDITIONAL_CASES]
            for (suite, initial, seed), episode in zip(ADDITIONAL_CASES, episodes, strict=True):
                identity = (episode["suite"], episode["init_state"], episode["seed"], episode["task_id"],
                            episode["actions_per_chunk"], episode["trial_limit"], episode["runtime"],
                            episode["denoising_steps"])
                if (identity != (suite, initial, seed, 0, 4, 280, variant.runtime, variant.steps)
                        or (episode["power_mode"] or "").rstrip().split("\n")[-1] != str(mode_index)):
                    raise ValueError(f"{key}: closed-loop protocol changed")
                token = episode["initial_observation_sha256"]
                if paired.setdefault(seed, token) != token:
                    raise ValueError(f"{key}: initial observation differs for seed {seed}")
            with_rollouts(row, episodes)
        rows.append(row)
    complete = {row["id"] for row in rows} == set(BY_KEY) and len(order) >= 3 and all(
        row["observed_rounds"] == row["scheduled_rounds"] == len(order)
        and (row["timing_errors"] or (row.get("verified_memory_rounds", 0) >= 2 and has_objectives(row, ENGINEERING)))
        for row in rows) and all(not row["timing_errors"] for row in rows if row["id"] in {"torch", "trt-fp16"})
    shortlist = profiles(rows, ENGINEERING) if complete else {}
    evaluation = set(shortlist.values()) | {"torch", "trt-fp16"}
    fp16 = [row for row in rows if BY_KEY[row["id"]].engine == "trt-fp16" and row["quality_pass"] is True]
    if shortlist and fp16:
        evaluation.add(min(fp16, key=lambda row: (row["latency_ms"], row["id"]))["id"])
    closed_complete = complete and evaluation <= {row["id"] for row in rows if has_objectives(row, DEPLOYMENT)}
    ranked = [row for row in rows if row["quality_pass"] is True]
    return {"status": "held-out-evaluation" if closed_complete else "offline-screening",
            "checkpoint": IDENTITY, "rows": rows, "profiles": profiles(rows, DEPLOYMENT) if closed_complete else {},
            "offline_shortlist": shortlist,
            "evaluation_required": sorted(evaluation) if shortlist else [],
            "frontier": [row["id"] for row in frontier(ranked, DEPLOYMENT)] if closed_complete else [],
            "offline_frontier": [row["id"] for row in frontier(ranked, ENGINEERING)] if complete else [],
            "memory_axis": "gpu_active_bytes", "objectives": list(DEPLOYMENT)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", type=Path, help="Published Phase 6 artifact root")
    mode.add_argument("--matrix", type=Path, help="Measured Phase 6.5 artifact root")
    parser.add_argument("--closed", type=Path, help="Additional rollouts grouped by configuration")
    parser.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = historical(args.reference, args.assets) if args.reference else measured(args.matrix, args.closed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fields = list(dict.fromkeys(key for row in result["rows"] for key in row))
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["rows"])


if __name__ == "__main__":
    main()
