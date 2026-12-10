"""Measure checkpoint spectra and cache nested FP16 factors, without evaluation targets."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from math import prod
from pathlib import Path
from time import perf_counter

import torch

from vla_jetson.low_rank import budget_rank, reduced_svd, split_svd
from vla_jetson.smolvla_assets import REFINEMENT_EPISODES, manifest, sha256
from vla_jetson.smolvla_benchmark import infer, load_policy
from vla_jetson.smolvla_dataset import load_observations, verify_reference
from vla_jetson.smolvla_ptq import eligible_linears


RATIOS = (25, 50, 75, 90)
COMPONENTS = ("vision", "language", "expert")


def plans(layers: dict) -> dict:
    mlps = {name: layer for name, layer in layers.items() if "factor_file" in layer}
    result = {f"rank-{ratio}": {name: layer["budgets"][str(ratio)]["rank"] for name, layer in mlps.items()}
              for ratio in RATIOS}
    for component in COMPONENTS:
        result[f"{component}-75"] = {name: layer["budgets"]["75"]["rank"] for name, layer in mlps.items()
                                     if layer["component"] == component}
    result["energy-95"] = {name: layer["rank_for_energy"]["95"] for name, layer in mlps.items()
                           if layer["rank_for_energy"]["95"] <= layer["budgets"]["90"]["rank"]}
    ordered = sorted(mlps, key=lambda name: (mlps[name]["budgets"]["90"]["relative_frobenius"], name))
    result["selective-8"] = {name: mlps[name]["budgets"]["90"]["rank"] for name in ordered[:8]}
    return result


@torch.no_grad()
def prepare(assets: Path, statistics: Path, output: Path, threads: int) -> None:
    torch.set_num_threads(threads)
    checkpoint = assets / "model/model.safetensors"
    digest = sha256(checkpoint)
    if digest != manifest()["model"]["weights_sha256"]:
        raise ValueError("Checkpoint differs from the pinned Phase 3.5 checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    reference = json.loads(statistics.read_text(encoding="utf-8"))
    verify_reference(assets / "dataset", reference, REFINEMENT_EPISODES)
    policy, pre, post, _ = load_policy(assets.resolve(), reference["stats"], torch.float16)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    dense_parameters = sum(param.numel() for param in policy.parameters())
    # One matched forward records invocation rows for FLOP accounting only.
    # Plans below depend solely on checkpoint spectra.
    _, _, windows = load_observations(assets / "dataset", policy.config.chunk_size, 0, 8, REFINEMENT_EPISODES)
    shapes = Counter()
    with ExitStack() as cleanup:
        for name, _, module in eligible_linears(policy):
            def record(layer, inputs, name=name):
                shapes[(name, prod(inputs[0].shape[:-1]))] += 1

            cleanup.callback(module.register_forward_pre_hook(record).remove)
        trial = infer(torch, policy, pre, post, windows[0], 1733, False, torch.float16, True)
    del windows
    policy.cpu()
    torch.cuda.empty_cache()
    start = perf_counter()
    layers = {}
    for index, (name, component, module) in enumerate(eligible_linears(policy)):
        weight = module.weight
        n, k = weight.shape
        u, s, vh = reduced_svd(weight)
        cumulative = s.double().square().cumsum(0)
        normalized = cumulative / cumulative[-1] if cumulative[-1] else torch.ones_like(cumulative)
        energy_ranks = {str(level): int(torch.searchsorted(normalized, level / 100).item()) + 1
                        for level in (50, 90, 95, 99)}
        budgets = {}
        if min(n, k) >= 16:
            for ratio in RATIOS:
                r = budget_rank(k, n, ratio / 100)
                retained = normalized[r - 1].item()
                budgets[str(ratio)] = {"rank": r, "retained_energy": retained,
                                      "relative_frobenius": max(0.0, 1 - retained) ** 0.5}
        row = {"component": component, "shape": [n, k], "rank_for_energy": energy_ranks, "budgets": budgets,
               "singular_values": s.tolist(), "bias_parameters": n if module.bias is not None else 0,
               "row_counts": {str(m): count for (layer, m), count in shapes.items() if layer == name}}
        if component in COMPONENTS and ".mlp." in name and budgets:
            rank = budgets["90"]["rank"]
            up, down = split_svd(u, s, vh, rank)
            filename = f"factors-{index:03}.pt"
            torch.save({"up": up.half().contiguous(), "down": down.half().contiguous()}, output / filename)
            row.update(factor_file=filename, factor_sha256=sha256(output / filename))
        layers[name] = row
        if (index + 1) % 20 == 0:
            print(f"Decomposed {index + 1} layers in {perf_counter() - start:.1f} s", flush=True)
    result = {"version": 1, "weight_sha256": digest, "svd": "exact reduced torch.linalg.svd on CPU FP32 from FP16 weights",
              "torch": torch.__version__, "cpu_threads": threads, "decomposition_seconds": perf_counter() - start,
              "model_parameters": dense_parameters,
              "flop_reference": {key: trial[key] for key in ("episode", "frame", "seed", "noise_sha256")},
              "layers": layers, "plans": plans(layers)}
    (output / "spectra.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Finished {len(layers)} spectra and {sum('factor_file' in row for row in layers.values())} factor pairs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--statistics", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    prepare(args.assets, args.statistics, args.output, args.threads)


if __name__ == "__main__":
    main()
