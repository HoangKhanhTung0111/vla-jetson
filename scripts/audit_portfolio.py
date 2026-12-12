"""Recheck portfolio measurements and export selected, path-free historical evidence."""

import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean
import tarfile

from scripts.analyze_phase65 import DEPLOYMENT, ENGINEERING, frontier, profiles
from scripts.summarize_edge import packed_actions
from vla_jetson.benchmark_metrics import action_error, percentile, quality, rail_energy, timing


DATA = Path("docs/data")
SO100 = {
    "phase2": ("baseline", "baseline-replay", "reference-normalization"),
    "phase25": tuple(f"{sweep}-{precision}" for sweep in (1, 2) for precision in ("fp32", "fp16", "bf16")),
    "phase3": ("fp16", "w8a16", "w4a16", "fake-w4a16", "vision-w4a16", "language-w4a16", "expert-w4a16",
               "projections-w4a16", "selective", "w8a8-qdq"),
    "phase35": ("fp16-control", "expert-int4", "language-int8", "mixed-native", "stage-w8", "stage-w4", "trt-gate-pilot"),
    "phase4": ("fp16-start", "rank-25", "rank-50", "rank-75", "rank-90", "vision-75", "language-75", "expert-75",
               "energy-95", "selective-8", "fp16-end", "selective-8-reload", "selective-1"),
    "phase45/validation": ("fp16-start", "vanilla-target10", "weighted-target10", "sequential", "vanilla-hardware",
                           "weighted-hardware", "fp16-end"),
    "phase45/heldout": ("fp16-start", "weighted-hardware", "vanilla-hardware", "fp16-end"),
}
CONTROL = {"phase3": "fp16", "phase35": "fp16-control", "phase4": "fp16-start",
           "phase45/validation": "fp16-start", "phase45/heldout": "fp16-start"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, name):
    """Compare numerical trees with tolerance for host-dependent floating reduction."""
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for key, value in expected.items():
            same(actual[key], value, f"{name}/{key}")
    elif isinstance(expected, (tuple, list)) and isinstance(actual, (tuple, list)) and len(expected) == len(actual):
        for index, (lhs, rhs) in enumerate(zip(actual, expected)):
            same(lhs, rhs, f"{name}/{index}")
    elif type(expected) is float and type(actual) in (float, int):
        require(isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-10), f"Different metric at {name}")
    else:
        require(actual == expected, f"Different evidence at {name}")


def receipt(root, path):
    return {"file": path.relative_to(root).as_posix(), "sha256": sha256(path.read_bytes()).hexdigest()}


def window_identity(row):
    return [row[key] for key in ("episode", "frame", "seed", "state", "target")] + [row.get("noise_sha256")]


def export_so100(root):
    groups = {}
    for group, names in SO100.items():
        baseline = read(root / group / CONTROL.get(group, names[0]) / "benchmark.json")
        windows = [window_identity(row) for row in baseline["trials"]]
        baseline_actions = [step for row in baseline["trials"] for step in row["prediction"]]
        groups[group] = {}
        for name in names:
            path = root / group / name / "benchmark.json"
            run = read(path)
            trials = run["trials"]
            settings = run["settings"]
            same([window_identity(row) for row in trials], windows, f"{group}/{name} windows")
            durations = {key: [row[key + "_ms"] for row in trials] for key in ("policy", "pipeline")}
            same({key: timing(values) for key, values in durations.items()}, run["timing"], f"{group}/{name} timing")
            joints = settings["action_joint_order"] if "full_chunk_by_dimension" in run["quality"]["policy"] else None
            same(quality(trials, joints), run["quality"], f"{group}/{name} quality")
            summary = {"source": receipt(root, path), "model": run["assets"]["model"],
                       "dataset": run["assets"]["dataset"], "versions": run["versions"],
                       "warmups": settings["warmups"], "chunk_size": settings["chunk_size"], "flow_steps": settings["flow_steps"],
                       "precision": settings["precision"], "power_mode": settings["power_mode"],
                       "joints": settings["action_joint_order"], "n": len(trials), "timing": run["timing"],
                       "windows_and_seed": [row[:3] for row in windows], "samples_ms": durations,
                       "quality": run["quality"], "memory": run["memory"], "telemetry": run["telemetry"],
                       "checkpoint_bytes": run["model"]["checkpoint_bytes"], "parameters": run["model"]["parameters"]}
            if "energy" in run:
                samples = [{"elapsed_ms": float(row["elapsed_ms"]), "vdd_in_mw": float(row["vdd_in_mw"]) if row["vdd_in_mw"] else None}
                           for row in csv_rows(path.with_name("tegrastats.csv"))]
                energy = rail_energy(samples, run["measured_window_seconds"] * 1000, len(trials))
                same(energy, run["energy"], f"{group}/{name} energy")
                summary["estimated_board_energy"] = run["energy"]
            if group in CONTROL:
                actions = [step for row in trials for step in row["prediction"]]
                summary["paired_drift_from_control"] = action_error(actions, baseline_actions)
            if run.get("phase3", {}).get("archive"):
                summary["archive_bytes"] = run["phase3"]["archive"]["bytes"]
            if "phase4" in run:
                summary["archive_bytes"] = run["phase4"]["archive"]["bytes"]
                summary["linear_flops"] = run["phase4"]["eligible_linear_flops"]
                summary["parameters"] = run["phase4"]["parameters"]
            groups[group][name] = summary
    return groups


def export_device(root):
    path = root / "phase9/original-phase1/phase1-jetson.json"
    run = read(path)
    test_log = path.with_name("phase1-jetson-tests.log")
    require("Ran 8 tests" in test_log.read_text(encoding="utf-8"), "Phase 1 test count changed")
    return {"source": receipt(root, path), "test_log": receipt(root, test_log),
            "cross_check": receipt(root, path.with_name("phase1-jetson-native.txt")),
            "system": run["system"], "python": run["python"]["version"], "gpu": run["gpu"],
            "jetson_core": run["jetson"]["l4t_core_package_version"], "ram": run["ram"],
            "tensorrt": run["tensorrt"], "tests": 8,
            "storage": {key: run["storage"][key] for key in ("total_bytes", "free_bytes")}}


def export_so100_probes(root):
    traces = {}
    for variant in ("fp16", "w8a16", "w4a16"):
        path = root / "phase35" / f"{variant}-kernels.json"
        run = read(path)
        groups = run["kernels_by_launch_range"]
        dequant = [row for name, row in groups.items() if name.startswith("dequant_")]
        same(sum(row["kernels"] for row in groups.values()), run["total_cuda_kernels"], variant)
        traces[variant] = {"source": receipt(root, path), "launches": run["total_cuda_kernels"],
                           "dequant_launches": sum(row["kernels"] for row in dequant),
                           "dequant_gpu_ms": sum(row["gpu_ms"] for row in dequant), "kernel_groups": groups}
    cases = {"gemm": "phase35/micro.json", "tensor_train": "phase4/tensor-train.json",
             "activation_aware_selection": "phase45/freeze.json"}
    return {"nsight": traces} | {name: {"source": receipt(root, root / file), "data": read(root / file)}
                                for name, file in cases.items()}


def export_libero(root):
    closed = {}
    for case in ("local-seed42", "local-object-seed43", "jetson-seed42", "jetson-object-seed43"):
        path = root / "phase5" / case / "episode.json"
        run = read(path)
        steps = [json.loads(line) for line in path.with_name("steps.jsonl").read_text(encoding="utf-8").splitlines()]
        require(len(steps) == run["steps"] and steps[-1]["success"] == run["success"], f"Rollout trace {case} differs")
        same(timing([row["inference_ms"] for row in steps]), run["latencies"]["inference_ms"], case)
        closed[case] = {"source": receipt(root, path), "steps_source": receipt(root, path.with_name("steps.jsonl"))} | {
            key: run[key] for key in ("suite", "task_id", "seed", "steps", "success", "stop_reason", "wall_seconds",
                                     "simulated_seconds", "init_state", "initial_observation_sha256", "latencies")}
    phase6 = root / "phase6"
    audit_path = phase6 / "audit.json"
    native = read(audit_path)
    runs, reference = {}, None
    for label in ("bench-torch-fp16", "bench-torch-static", "bench-trt-fp16", "bench-trt-selective", "bench-trt-maximum",
                  "bench-trt-five", "bench-trt-graph-expert"):
        path = phase6 / "jetson-evidence" / label / "benchmark.json"
        run = read(path)
        samples = run["measurements"]
        observation_ids = [(item["sha256"], item["noise_sha256"]) for item in samples]
        actions = [step for row in samples for step in row["actions"]]
        if reference is None:
            reference = observation_ids, actions
        else:
            same(observation_ids, reference[0], f"{label} observations and noise")
        durations = [row["inference_ms"] for row in samples]
        same(timing(durations), run["inference"], label)
        resources = run["resources"]
        energy = rail_energy(resources["tegrastats"], resources["duration_ms"], resources["prediction_calls"])
        same(energy, resources["board_energy_estimate"], f"{label} energy")
        runs[label] = {"source": receipt(root, path), "observations": observation_ids, "inference_ms": durations,
                       "inference": run["inference"], "denoising_steps": run["backend"]["denoising_steps"],
                       "estimated_board_energy": energy, "peak_sampled_board_ram_mib":
                       max(row["ram_used_mib"] for row in resources["tegrastats"] if row["ram_used_mib"] is not None),
                       "pooled_drift_from_torch": action_error(actions, reference[1])}
    return {"phase5": closed, "phase6": {"runs": runs, "native_audit_source": receipt(root, audit_path),
                                          "native_traces": native["traces"], "engines": native["engines"]}}


def table_values(markdown, title):
    section = markdown.split(title + "\n", 1)[1].split("\n##", 1)[0]
    return [[cell.strip() for cell in line.strip("|").split("|")][1:]
            for line in section.splitlines() if line.startswith("|")][2:]


def verify_public_tables(data):
    markdown = Path("README.md").read_text(encoding="utf-8")
    so100 = read(data / "phase9/so100.json")
    for group, runs in so100.items():
        for name, run in runs.items():
            samples = run["samples_ms"]
            require(len(samples["policy"]) == len(samples["pipeline"]) == run["n"], f"Chunk count {group}/{name}")
            same({key: timing(values) for key, values in samples.items()}, run["timing"], f"{group}/{name}")
    quantized = [so100["phase3"][name] for name in ("fp16", "w8a16", "w4a16", "fake-w4a16", "w8a8-qdq")]
    same(table_values(markdown, "### Packed quantization · Phase 3 matched replay"), [
        [f"{row['timing']['policy']['mean_ms']:,.0f}", f"{row['archive_bytes'] / 1e6:,.2f}",
         f"{row['memory']['cuda']['peak_allocated_bytes'] / 2**30:.3f}", f"{row['paired_drift_from_control']['mae']:.2f}"]
        for row in quantized], "README Phase 3 table")

    library = read(data / "phase9/libero.json")["phase6"]["runs"]
    for name, run in library.items():
        same(timing(run["inference_ms"]), run["inference"], name)
    faster = library["bench-torch-fp16"]["inference"]["mean_ms"] / library["bench-trt-fp16"]["inference"]["mean_ms"]
    require(f"{faster:.2f}×" in markdown, "README FP16 speed ratio changed")

    pareto = read(data / "phase65-final.json")
    rows = pareto["rows"]
    qualified = [row for row in rows if row["quality_pass"]]
    same(profiles(rows, DEPLOYMENT), pareto["profiles"], "Phase 6.5 profiles")
    same([row["id"] for row in frontier(qualified, DEPLOYMENT)], pareto["frontier"], "Phase 6.5 deployment frontier")
    same([row["id"] for row in frontier(qualified, ENGINEERING)], pareto["offline_frontier"], "Phase 6.5 offline frontier")
    outcomes = [f"{row['task_successes']}/{row['task_episodes']}" if row.get("task_episodes") else
                ("—" if row["quality_pass"] else "Drift gate failed") for row in rows]
    same(table_values(markdown, "## LIBERO · Runtime optimization and deployment trade-offs"), [
        [f"{row['latency_ms']:,.2f}", f"{row['board_ram_mib']:,}", f"{row['gpu_active_bytes'] / 2**30:.3f}",
         f"{row['deployable_bytes'] / 1e9:.2f}", f"{row['energy_j_per_chunk']:.2f}", f"{row['chunk_mae']:.5f}", outcome]
        for row, outcome in zip(rows, outcomes, strict=True)], "README Phase 6.5 table")

    phase7 = read(data / "phase7-edge.json")["offline"]
    require(all(phase7[key]["bitwise_fp32_match"] and phase7[key]["measurements"] == 24 for key in ("speed", "memory")),
            "Phase 7 replay receipt changed")


def verify_phase8(data):
    base = data / "phase8"
    summary = read(base / "overhead-summary.json")
    samples = csv_rows(base / "overhead-predictions.csv")
    require(len(samples) == 96 and all(float(row["same_profile_max_abs"]) == 0 for row in samples), "Phase 8 replay changed")
    identity = {}
    with tarfile.open(base / "overhead-raw.tar.gz", "r:gz") as archive:
        for block, condition in enumerate(("off", "on", "on", "off")):
            for profile in ("speed", "memory"):
                name = f"{block}-{condition}/replay/{profile}.json"
                with archive.extractfile(name) as source:
                    replay = json.load(source)["measurements"]
                require(len(replay) == 12 and len({row["sha256"] for row in replay}) == 12, "Unmatched Phase 8 replay")
                for row in replay:
                    key = profile, row["sha256"]
                    encoded = packed_actions(row["actions"])
                    require(identity.setdefault(key, encoded) == encoded, "Phase 8 repeated predictions differ")
    require(len(identity) == 24, "Phase 8 replay sample identities changed")
    for profile, comparison in summary["comparison"].items():
        for condition in ("off", "on"):
            chosen = [row for row in samples if row["profile"] == profile and row["monitoring"] == condition]
            require(len(chosen) == 24, "Phase 8 condition size changed")
            values = [float(row["rtt_ms"]) for row in chosen]
            same(mean(values), comparison[condition]["rtt_ms"]["mean"], profile)
            same(percentile(values, .95), comparison[condition]["rtt_ms"]["p95"], profile)
        ratio = comparison["on"]["rtt_ms"]["mean"] / comparison["off"]["rtt_ms"]["mean"]
        same(100 * (ratio - 1), comparison["mean_rtt_delta_pct"], profile)
    rollout = read(base / "rollout-summary.json")
    steps = csv_rows(base / "rollout-steps.csv")
    require(len(steps) == rollout["steps"] and (steps[-1]["success"] == "True") == rollout["success"], "Phase 8 result changed")
    require(sum(bool(row["noise_sha256"]) for row in steps) == rollout["model_ms"]["count"], "Phase 8 chunk count changed")
    board = [{"elapsed_ms": float(row["elapsed_ms"]), "vdd_in_mw": float(row["vdd_in_mw"]) if row["vdd_in_mw"] else None}
             for row in csv_rows(base / "rollout-tegrastats.csv")]
    same(rail_energy(board, rollout["policy"]["duration_ms"], rollout["policy"]["prediction_calls"]),
         rollout["policy"]["board_energy_estimate"], "Phase 8 rollout energy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Also check retained board artifacts and export selected evidence")
    parser.add_argument("--output", type=Path, help="Optional directory for regenerated evidence files")
    args = parser.parse_args()
    if args.output and not args.archive:
        parser.error("--output requires --archive")
    if args.archive:
        receipts = {"device.json": export_device(args.archive), "so100.json": export_so100(args.archive),
                    "so100-probes.json": export_so100_probes(args.archive), "libero.json": export_libero(args.archive)}
        for file, evidence in receipts.items():
            if args.output:
                args.output.mkdir(parents=True, exist_ok=True)
                (args.output / file).write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            else:
                same(evidence, read(DATA / "phase9" / file), file)
        print(f"Historical evidence verified for {sum(map(len, SO100.values()))} SO-100 runs and 11 LIBERO runs")
    verify_public_tables(DATA)
    verify_phase8(DATA)
    print("Public timing, README tables, deployment Pareto profiles, replay and rollout energy verified")


if __name__ == "__main__":
    main()
