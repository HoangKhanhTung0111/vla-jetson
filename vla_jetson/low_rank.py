"""Truncate a PyTorch SVD and execute the resulting two FP linear maps."""

from math import floor

import torch
from torch import nn
from torch.nn import functional as F


def reduced_svd(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if weight.ndim != 2 or not weight.is_floating_point() or not weight.numel():
        raise ValueError("SVD requires a nonempty floating-point matrix")
    if weight.dtype in (torch.float16, torch.bfloat16):
        weight = weight.float()
    return torch.linalg.svd(weight, full_matrices=False)


def split_svd(u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [out, rank] and [rank, in] factors, splitting sqrt(s) between them."""
    if not 1 <= rank <= s.numel():
        raise ValueError("Rank must be in [1, min(out_features, in_features)]")
    scale = s[:rank].sqrt()
    return u[:, :rank] * scale, scale[:, None] * vh[:rank]


def truncated_svd(weight: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    return split_svd(*reduced_svd(weight), rank)


def weight_cost(inputs: int, outputs: int, rank: int | None = None, rows: int = 1) -> dict:
    weights = inputs * outputs if rank is None else rank * (inputs + outputs)
    return {"weight_parameters": weights, "multiply_add_flops": 2 * rows * weights}


def budget_rank(inputs: int, outputs: int, ratio: float, alignment: int = 8) -> int:
    """Round down to alignment at a fraction of the break-even rank."""
    if min(inputs, outputs, alignment) < 1 or not 0 < ratio < 1:
        raise ValueError("Dimensions and alignment must be positive, and ratio must be between zero and one")
    cap = floor(ratio * inputs * outputs / (inputs + outputs))
    if cap < 1:
        raise ValueError("The budget cannot hold one factor pair")
    return (cap // alignment) * alignment or cap


class FactorizedLinear(nn.Module):
    def __init__(self, up: torch.Tensor, down: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        if up.ndim != 2 or down.ndim != 2 or up.shape[1] != down.shape[0] or up.dtype != down.dtype:
            raise ValueError("Expected same-dtype factors shaped [out, rank] and [rank, in]")
        if bias is not None and tuple(bias.shape) != (up.shape[0],):
            raise ValueError("Expected one bias value per output")
        self.in_features, self.out_features = down.shape[1], up.shape[0]
        self.rank = up.shape[1]
        self.down = nn.Parameter(down.detach().contiguous(), requires_grad=False)
        self.up = nn.Parameter(up.detach().contiguous(), requires_grad=False)
        self.bias = nn.Parameter(bias.detach(), requires_grad=False) if bias is not None else None

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(activations, self.down), self.up, self.bias)
