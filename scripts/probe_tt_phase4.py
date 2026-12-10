"""Validate TT-Matrix contraction and probe real SmolVLA weights on the Orin."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn import functional as F

from scripts.micro_phase35 import measure
from vla_jetson.low_rank import FactorizedLinear, reduced_svd, split_svd, weight_cost
from vla_jetson.smolvla_assets import manifest, sha256
from vla_jetson.tensor_train import TTMatrixLinear, matrix_cores, reconstruct_tt, tt_svd


def dense_for_check(cores: list[torch.Tensor]) -> torch.Tensor:
    """Reconstruct offline for the oracle. TTMatrixLinear never calls this."""
    from math import prod

    dims = len(cores)
    tensor = reconstruct_tt([core.flatten(1, 2) for core in cores])
    paired = tensor.reshape(*(mode for core in cores for mode in core.shape[1:3]))
    ordered = paired.permute(*range(0, 2 * dims, 2), *range(1, 2 * dims, 2))
    return ordered.reshape(prod(core.shape[1] for core in cores), prod(core.shape[2] for core in cores))


def relative_error(actual, expected) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


@torch.inference_mode()
def probe(checkpoint: Path) -> dict:
    digest = sha256(checkpoint)
    if digest != manifest()["model"]["weights_sha256"]:
        raise ValueError("TT experiment requires the pinned checkpoint")
    torch.manual_seed(733)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    # Small exact known answer. First verify plain TT-SVD, then a TT matrix and its direct inference.
    toy_tensor = torch.einsum("i,j,k->ijk", torch.arange(1, 4.).double(), torch.arange(1, 5.).double(),
                              torch.arange(1, 3.).double())
    torch.testing.assert_close(reconstruct_tt(tt_svd(toy_tensor, 1)), toy_tensor)
    synthetic = [torch.randn(1, 4, 4, 2), torch.randn(2, 4, 4, 2), torch.randn(2, 4, 4, 1)]
    known = dense_for_check(synthetic)
    recovered = matrix_cores(known, (4, 4, 4), (4, 4, 4), 2)
    torch.testing.assert_close(dense_for_check(recovered), known, atol=2e-5, rtol=1e-5)
    toy_model = TTMatrixLinear([core.cuda().half() for core in recovered])
    toy_x = torch.randn(3, 64, device="cuda", dtype=torch.float16) * 0.1
    toy_out = toy_model(toy_x).float()
    toy_oracle = F.linear(toy_x.float(), dense_for_check([core.half().float() for core in recovered]).cuda())
    torch.testing.assert_close(toy_out, toy_oracle, atol=0.02, rtol=0.006)

    name = "model.vlm_with_expert.lm_expert.layers.0.mlp.gate_proj.weight"
    with safe_open(checkpoint, framework="pt") as source:
        fp16_weight = source.get_tensor(name).half()
    weight = fp16_weight.cuda()
    n, k = weight.shape
    m = 50
    x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
    dense_y = F.linear(x, weight)
    rows = []
    for output_modes, input_modes in (((8, 16, 16), (6, 10, 12)), ((16, 16, 8), (12, 10, 6))):
        for cap in (4, 8, 16, 32):
            cores = [core.half() for core in matrix_cores(fp16_weight, output_modes, input_modes, cap)]
            reference = dense_for_check([core.float() for core in cores])
            module = TTMatrixLinear([core.cuda() for core in cores])
            series = measure(lambda: module(x))
            actual = module(x).float()
            oracle = F.linear(x.float(), reference.cuda())
            torch.testing.assert_close(actual, oracle, atol=0.025, rtol=0.01)
            rows.append({"input_modes": input_modes, "output_modes": output_modes, "ranks": module.ranks,
                         **module.cost(m), **series, "relative_weight_error": relative_error(reference, fp16_weight),
                         "relative_output_error": relative_error(actual, dense_y),
                         "oracle_max_abs": (actual - oracle).abs().max().item()})
    comparable = []
    u, s, vh = reduced_svd(fp16_weight)
    for budget in sorted({row["weight_parameters"] for row in rows}):
        rank = budget // (n + k)
        if rank < 1:
            continue
        up, down = (factor.cuda().half() for factor in split_svd(u, s, vh, rank))
        module = FactorizedLinear(up, down)
        comparable.append({"rank": rank, "tt_budget": budget, **weight_cost(k, n, rank, m),
                           "relative_weight_error": float((s[rank:].square().sum() / s.square().sum()).sqrt()),
                           **measure(lambda: module(x))})
    return {"torch": torch.__version__, "checkpoint_sha256": digest, "layer": name, "shape": [m, k, n],
            "warmups": 8, "iterations": 30,
            "toy": {**toy_model.cost(3), "dense_weight_parameters": 64 * 64,
                    "oracle_max_abs": (toy_out - toy_oracle).abs().max().item()},
            "dense": {**weight_cost(k, n, rows=m), **measure(lambda: F.linear(x, weight))},
            "tensor_train": rows, "svd_at_tt_budget": comparable}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(probe(args.checkpoint), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
