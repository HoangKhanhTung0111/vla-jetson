"""Install a checkpoint-bound SVD plan while preserving the sensitive projections."""

import json
from pathlib import Path

import torch
from torch import nn

from .low_rank import FactorizedLinear, weight_cost
from .smolvla_assets import sha256
from .smolvla_ptq import eligible_linears


@torch.no_grad()
def install_plan(policy: nn.Module, bundle: Path, plan: str, checkpoint_sha256: str) -> dict:
    receipt = bundle / "spectra.json"
    spec = json.loads(receipt.read_text(encoding="utf-8"))
    dense = {name: (component, layer) for name, component, layer in eligible_linears(policy)}
    if spec["version"] != 1 or spec["weight_sha256"] != checkpoint_sha256 or dense.keys() != spec["layers"].keys():
        raise ValueError("The factor bundle is for a different checkpoint or policy topology")
    ranks = {} if plan == "fp16" else spec["plans"][plan]
    if not ranks and plan != "fp16":
        raise ValueError(f"No layers qualify for {plan}")
    changes = {}
    dense_flops = 0
    original_total = sum(p.numel() for p in policy.parameters())
    for name, (component, layer) in dense.items():
        row = spec["layers"][name]
        if list(layer.weight.shape) != row["shape"] or component != row["component"]:
            raise ValueError(f"Layer geometry changed for {name}")
        n, k = layer.weight.shape
        token_rows = sum(int(m) * calls for m, calls in row["row_counts"].items())
        before = weight_cost(k, n, rows=token_rows)
        dense_flops += before["multiply_add_flops"]
        if name not in ranks:
            continue
        rank = ranks[name]
        after = weight_cost(k, n, rank, rows=token_rows)
        if (component not in ("vision", "language", "expert") or ".mlp." not in name
                or after["weight_parameters"] >= before["weight_parameters"]):
            raise ValueError(f"Cannot apply factors to {name} with rank {rank}")
        source = bundle / Path(row["factor_file"]).name
        if sha256(source) != row["factor_sha256"]:
            raise ValueError(f"Cached factors were modified for {name}")
        factors = torch.load(source, map_location="cpu", weights_only=True)
        if (factors["up"].shape != (n, row["budgets"]["90"]["rank"])
                or factors["down"].shape != (factors["up"].shape[1], k)
                or not 0 < rank <= factors["up"].shape[1]
                or any(factor.dtype != torch.float16 or not torch.isfinite(factor).all().item()
                       for factor in factors.values())):
            raise ValueError(f"Unexpected factor tensors for {name}")
        up = factors["up"][:, :rank].contiguous().to(layer.weight)
        down = factors["down"][:rank].contiguous().to(layer.weight)
        replacement = FactorizedLinear(up, down, layer.bias).eval()
        parent, _, attribute = name.rpartition(".")
        setattr(policy.get_submodule(parent), attribute, replacement)
        changes[name] = {"component": component, "rank": rank, "token_rows": token_rows,
                         "dense_weight_parameters": before["weight_parameters"],
                         "factor_weight_parameters": after["weight_parameters"],
                         "saved_flops": before["multiply_add_flops"] - after["multiply_add_flops"]}
    saved_parameters = sum(row["dense_weight_parameters"] - row["factor_weight_parameters"] for row in changes.values())
    total = sum(p.numel() for p in policy.parameters())
    if len(changes) != len(ranks) or original_total != spec["model_parameters"] or original_total - saved_parameters != total:
        raise ValueError("Factor plan and policy parameter counts disagree")
    return {"plan": plan, "spectra_sha256": sha256(receipt), "layers": changes,
            "dense_parameters": original_total, "parameters": total,
            "dense_eligible_linear_flops": dense_flops,
            "eligible_linear_flops": dense_flops - sum(row["saved_flops"] for row in changes.values()),
            "flop_reference": spec["flop_reference"]}
