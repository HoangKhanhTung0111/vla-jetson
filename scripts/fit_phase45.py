"""Fit equal-rank vanilla and weighted factors from calibration input moments."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import torch

from vla_jetson.activation_svd import RIDGE, ROWS_PER_CALL, covariance_inputs, fit_candidates
from vla_jetson.low_rank import FactorizedLinear, budget_rank
from vla_jetson.phase45_data import splits, verify_split
from vla_jetson.smolvla_assets import MODEL_SHA256, sha256
from vla_jetson.smolvla_benchmark import infer, load_policy
from vla_jetson.smolvla_dataset import load_observations, verify_reference
from vla_jetson.smolvla_ptq import eligible_linears
from vla_jetson.benchmark_metrics import action_error


COMPONENTS = ("vision", "language", "expert")
RANK_BUDGETS = (25, 50, 75, 90)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_windows(policy, processors, windows, seed=2718):
    return [infer(torch, policy, *processors, example, seed + i, False, torch.float16, True)
            for i, example in enumerate(windows)]


def flat(trials):
    return [action for row in trials for action in row["prediction"]]


def factor_layer(layer, item, ranks, output, index, *, vanilla):
    moment = item["gram"].cpu() / item["rows"]
    factors, errors, penalty = fit_candidates(layer.weight.detach().cpu().float(), moment, ranks, vanilla=vanilla)
    records = {}
    for method, (up, down) in factors.items():
        target = output / method / f"factors-{index:03}.pt"
        payload = {"up": up.half().contiguous(), "down": down.half().contiguous()}
        if any(not torch.isfinite(f).all().item() for f in payload.values()):
            raise ValueError(f"FP16 cast overflow for {target.name}")
        torch.save(payload, target)
        records[method] = {"factor_file": target.name, "factor_sha256": sha256(target)}
    return records, errors, penalty


def plans_for_layers(policy):
    return {name: (component, layer) for name, component, layer in eligible_linears(policy)
            if component in COMPONENTS and ".mlp." in name}


def start(args):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if sha256(args.assets / "model/model.safetensors") != MODEL_SHA256:
        raise ValueError("Unexpected model checkpoint")
    calibration = splits()["calibration"]
    files = verify_split(args.assets / "dataset", "calibration")
    reference = json.loads(args.statistics.read_text(encoding="utf-8"))
    verify_reference(args.assets / "dataset", reference, calibration)
    policy, pre, post, _ = load_policy(args.assets.resolve(), reference["stats"], torch.float16)
    _, _, windows = load_observations(args.assets / "dataset", policy.config.chunk_size, 0, 2, calibration)
    return policy, (pre, post), windows, files


@torch.inference_mode()
def fit(args):
    policy, processors, windows, files = start(args)
    args.output.mkdir(parents=True, exist_ok=False)
    methods = ("weighted", "vanilla")
    for method in methods:
        (args.output / method).mkdir()
    linears = {name: (component, layer) for name, component, layer in eligible_linears(policy)}
    mlps = plans_for_layers(policy)
    observed = defaultdict(Counter)
    with ExitStack() as stack:
        for name, (_, layer) in linears.items():
            def record(module, inputs, name=name):
                observed[name][inputs[0].numel() // module.in_features] += 1

            stack.callback(layer.register_forward_pre_hook(record).remove)
        anchor = run_windows(policy, processors, windows[:1])[0]
    with covariance_inputs({name: layer for name, (_, layer) in mlps.items()}) as stats:
        trials = run_windows(policy, processors, windows)
    if anchor["prediction"] != trials[0]["prediction"]:
        raise RuntimeError("Activation collection changed model outputs")
    elapsed = perf_counter()
    specs = {m: {} for m in methods}
    summaries = {}
    for index, (name, (component, layer)) in enumerate(linears.items()):
        n, k = layer.weight.shape
        row = {"shape": [n, k], "component": component, "row_counts": dict(observed[name])}
        for method in methods:
            specs[method][name] = row.copy()
        if name not in mlps:
            continue
        ranks = [budget_rank(k, n, ratio / 100) for ratio in RANK_BUDGETS]
        item = stats.pop(name)
        receipts, errors, ridge = factor_layer(layer, item, ranks, args.output, index, vanilla=True)
        for method in methods:
            specs[method][name].update(receipts[method], budgets={"90": {"rank": max(ranks)}})
        summaries[name] = row | {"class": f"{component}/{name.rsplit('.', 1)[1]}",
                                 "rank_options": ranks, "sampled_rows": item["rows"], "calls": dict(item["calls"]),
                                 "residual": errors, "ridge": ridge}
        if len(summaries) % 20 == 0:
            print(f"Fitted {len(summaries)} layer pairs in {perf_counter() - elapsed:.1f}s", flush=True)
    facts = {"version": 1, "weight_sha256": MODEL_SHA256,
             "model_parameters": sum(p.numel() for p in policy.parameters()),
             "flop_reference": {key: anchor[key] for key in ("episode", "frame", "seed", "noise_sha256")}}
    for method in methods:
        write(args.output / method / "spectra.json", facts | {"layers": specs[method], "plans": {}})
    write(args.output / "fit.json", facts | {"layers": summaries, "rows_per_call": ROWS_PER_CALL, "ridge": RIDGE,
                                           "calibration_files": files, "calibration_windows": [
                                               {key: trial[key] for key in facts["flop_reference"]} for trial in trials],
                                           "seconds_after_collection": perf_counter() - elapsed})


@torch.inference_mode()
def sequential(args):
    policy, processors, windows, _ = start(args)
    independent = json.loads((args.source / "weighted/spectra.json").read_text(encoding="utf-8"))
    ranks = independent["plans"][args.plan]
    original = flat(run_windows(policy, processors, windows))
    layers = plans_for_layers(policy)
    groups = []
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "weighted"
    target.mkdir()
    for component in COMPONENTS:
        selected = {name: layer for name, (scope, layer) in layers.items() if scope == component and name in ranks}
        if not selected:
            continue
        with covariance_inputs(selected) as stats:
            prefix = flat(run_windows(policy, processors, windows))
        records = {}
        for name, layer in selected.items():
            rank = ranks[name]
            index = len([n for group in groups for n in group["layers"]]) + len(records)
            item = stats.pop(name)
            receipt, error, penalty = factor_layer(layer, item, [rank], args.output, index, vanilla=False)
            row = independent["layers"][name]
            row.update(receipt["weighted"], budgets={"90": {"rank": rank}})
            obj = torch.load(target / row["factor_file"], map_location="cpu", weights_only=True)
            parent, _, child = name.rpartition(".")
            setattr(policy.get_submodule(parent), child, FactorizedLinear(obj["up"].to(layer.weight),
                                                                           obj["down"].to(layer.weight), layer.bias).eval())
            records[name] = {"rank": rank, "local_error": error["weighted"][str(rank)], "ridge": penalty,
                             "sampled_rows": item["rows"]}
        output = flat(run_windows(policy, processors, windows))
        groups.append({"component": component, "layers": records, "prefix_drift": action_error(prefix, original),
                       "cumulative_drift": action_error(output, original), "incremental_drift": action_error(output, prefix)})
    independent["plans"] = {"sequential": ranks}
    write(target / "spectra.json", independent)
    write(args.output / "sequential.json", {"source_plan": args.plan, "groups": groups})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--source", type=Path, help="Independent factor directory, for sequential refitting")
    parser.add_argument("--plan", default="target10")
    args = parser.parse_args()
    (sequential if args.source else fit)(args)


if __name__ == "__main__":
    main()
