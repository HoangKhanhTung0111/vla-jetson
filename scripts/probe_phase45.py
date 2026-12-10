"""Measure rank-dependent Orin GEMMs and validate one sentinel per projection class."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from scripts.fit_phase45 import flat, run_windows, write
from scripts.micro_phase35 import measure
from vla_jetson.benchmark_metrics import action_error
from vla_jetson.low_rank import FactorizedLinear, weight_cost
from vla_jetson.phase45_data import splits, verify_split
from vla_jetson.smolvla_assets import sha256
from vla_jetson.smolvla_benchmark import load_policy
from vla_jetson.smolvla_dataset import load_observations, verify_reference


def load_object(path):
    return json.loads(path.read_text(encoding="utf-8"))


@torch.inference_mode()
def hardware(fit, nsight):
    shapes = defaultdict(set)
    for layer in fit["layers"].values():
        n, k = layer["shape"]
        for m in layer["calls"]:
            shapes[(int(m), k, n)].update(layer["rank_options"])
    torch.manual_seed(418)
    trace = []
    output = {}
    for (m, k, n), ranks in sorted(shapes.items()):
        name = f"{m}x{k}x{n}"
        x = torch.randn(m, k, dtype=torch.float16, device="cuda") * 0.25
        dense = torch.randn(n, k, dtype=torch.float16, device="cuda") * k ** -0.5
        operations = [("dense", lambda x=x, weight=dense: F.linear(x, weight))]
        for rank in sorted(ranks):
            up = torch.randn(n, rank, dtype=torch.float16, device="cuda") * rank ** -0.5
            down = torch.randn(rank, k, dtype=torch.float16, device="cuda") * k ** -0.5
            layer = FactorizedLinear(up, down)
            actual = layer(x).float()
            expected = F.linear(x.float(), up.float() @ down.float())
            torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.006)
            operations.append((str(rank), lambda x=x, module=layer: module(x)))
        cases = {}
        for label, operation in operations:
            rank = None if label == "dense" else int(label)
            cases[label] = measure(operation) | weight_cost(k, n, rank, m) | {
                "intermediate_bytes": 0 if rank is None else 2 * m * rank,
                "minimum_intermediate_traffic_bytes": 0 if rank is None else 4 * m * rank}
            trace.append((f"gemm/phase45/{name}/{label}", operation))
        output[name] = cases
    if nsight:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for label, operation in trace:
                with torch.cuda.nvtx.range(label):
                    for _ in range(4):
                        operation()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
    return output


@contextmanager
def replace_one(policy, name, factor_path, rank):
    parent, _, attribute = name.rpartition(".")
    owner = policy.get_submodule(parent)
    layer = getattr(owner, attribute)
    data = torch.load(factor_path, weights_only=True, map_location="cpu")
    up = data["up"][:, :rank].contiguous().to(layer.weight)
    down = data["down"][:rank].contiguous().to(layer.weight)
    setattr(owner, attribute, FactorizedLinear(up, down, layer.bias).eval())
    try:
        yield
    finally:
        setattr(owner, attribute, layer)


@torch.inference_mode()
def sensitivity(args, fit):
    dataset = args.assets / "dataset"
    files = verify_split(dataset, "validation")
    episodes = splits()["validation"]
    reference = load_object(args.statistics)
    verify_reference(dataset, reference, episodes)
    policy, pre, post, _ = load_policy(args.assets.resolve(), reference["stats"], torch.float16)
    _, _, windows = load_observations(dataset, policy.config.chunk_size, 0, 1, episodes)
    baseline = run_windows(policy, (pre, post), windows, 1729)
    classes = defaultdict(list)
    for name, row in fit["layers"].items():
        classes[row["class"]].append(name)
    spec = load_object(args.fit / "weighted/spectra.json")
    sentinels = {}
    for tag, names in classes.items():
        name = sorted(names)[len(names) // 2]
        rank = fit["layers"][name]["rank_options"][2]
        path = args.fit / "weighted" / spec["layers"][name]["factor_file"]
        if sha256(path) != spec["layers"][name]["factor_sha256"]:
            raise ValueError(f"Unexpected sentinel factors for {name}")
        with replace_one(policy, name, path, rank):
            trials = run_windows(policy, (pre, post), windows, 1729)
        if [t["noise_sha256"] for t in trials] != [t["noise_sha256"] for t in baseline]:
            raise ValueError("Sentinel prediction noise does not match")
        sentinels[tag] = {"layer": name, "rank": rank,
                          "drift": action_error(flat(trials), flat(baseline)),
                          "per_window_drift": [action_error(trial["prediction"], control["prediction"])
                                               for trial, control in zip(trials, baseline, strict=True)]}
        print(tag, sentinels[tag]["drift"], flush=True)
    typical = max(median(row["drift"]["mae"] for row in sentinels.values()), 1e-6)
    for row in sentinels.values():
        row["sensitivity_weight"] = max(0.25, min(4.0, row["drift"]["mae"] / typical))
    return {"files": files, "windows": [{key: row[key] for key in ("episode", "frame", "seed", "noise_sha256")}
                                       for row in baseline], "sentinels": sentinels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--statistics", type=Path)
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("kind", choices=("hardware", "sensitivity"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    input_file = args.fit / "fit.json"
    fit = load_object(input_file)
    result = hardware(fit, args.nsight) if args.kind == "hardware" else sensitivity(args, fit)
    write(args.output, {"fit_sha256": sha256(input_file), "kind": args.kind, "data": result})


if __name__ == "__main__":
    main()
