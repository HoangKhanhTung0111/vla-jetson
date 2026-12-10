"""Educational TT-SVD and direct Tensor Train Matrix contraction."""

from math import prod

import torch
from torch import nn

from .low_rank import reduced_svd


def tt_svd(tensor: torch.Tensor, max_rank: int) -> list[torch.Tensor]:
    if tensor.ndim < 2 or not tensor.numel() or not tensor.is_floating_point() or max_rank < 1:
        raise ValueError("TT-SVD needs a nonempty floating tensor, at least two modes and a positive rank cap")
    cores = []
    tail = tensor
    left = 1
    for mode in tensor.shape[:-1]:
        u, s, vh = reduced_svd(tail.reshape(left * mode, -1))
        right = min(max_rank, s.numel())
        cores.append(u[:, :right].reshape(left, mode, right).contiguous())
        tail = s[:right, None] * vh[:right]
        left = right
    cores.append(tail.reshape(left, tensor.shape[-1], 1).contiguous())
    return cores


def reconstruct_tt(cores: list[torch.Tensor]) -> torch.Tensor:
    """Dense reconstruction for numerical tests and offline diagnostics."""
    out = cores[0].squeeze(0)
    for core in cores[1:]:
        out = torch.tensordot(out, core, dims=1)
    return out.squeeze(-1)


def matrix_cores(weight: torch.Tensor, output_modes: tuple[int, ...], input_modes: tuple[int, ...],
                 max_rank: int) -> list[torch.Tensor]:
    modes = len(output_modes)
    if (modes < 2 or modes != len(input_modes) or min(*output_modes, *input_modes) < 1
            or tuple(weight.shape) != (prod(output_modes), prod(input_modes))):
        raise ValueError("Input/output mode products must match [out_features, in_features]")
    paired = [axis for i in range(modes) for axis in (i, modes + i)]
    tensor = weight.reshape(*output_modes, *input_modes).permute(paired)
    cores = tt_svd(tensor.reshape(*(n * k for n, k in zip(output_modes, input_modes))), max_rank)
    return [core.reshape(core.shape[0], n, k, core.shape[-1])
            for core, n, k in zip(cores, output_modes, input_modes)]


class TTMatrixLinear(nn.Module):
    def __init__(self, cores: list[torch.Tensor], bias: torch.Tensor | None = None):
        super().__init__()
        if len(cores) < 2 or any(core.ndim != 4 or not core.numel() for core in cores):
            raise ValueError("Expected nonempty TT-Matrix cores shaped [left_rank, out, in, right_rank]")
        self.ranks = (cores[0].shape[0], *(core.shape[-1] for core in cores))
        if (self.ranks[0] != 1 or self.ranks[-1] != 1
                or any(core.shape[0] != rank for core, rank in zip(cores, self.ranks))):
            raise ValueError("Adjacent TT ranks must match and both boundary ranks must be one")
        self.output_modes = tuple(core.shape[1] for core in cores)
        self.input_modes = tuple(core.shape[2] for core in cores)
        self.out_features = prod(self.output_modes)
        self.in_features = prod(self.input_modes)
        if bias is not None and tuple(bias.shape) != (self.out_features,):
            raise ValueError("Expected one bias value per output")
        # Cache only a GEMM layout of each small core, not a dense weight.
        self.cores = nn.ParameterList(nn.Parameter(
            core.detach().permute(0, 2, 1, 3).reshape(core.shape[0] * core.shape[2], -1).contiguous(),
            requires_grad=False,
        ) for core in cores)
        self.bias = nn.Parameter(bias.detach(), requires_grad=False) if bias is not None else None

    def cost(self, rows: int) -> dict:
        output_prefix, input_tail = 1, self.in_features
        flops = 0
        intermediate = 0
        for n, k, left, right in zip(self.output_modes, self.input_modes, self.ranks, self.ranks[1:]):
            input_tail //= k
            flops += 2 * rows * output_prefix * input_tail * left * k * n * right
            output_prefix *= n
            intermediate = max(intermediate, rows * output_prefix * input_tail * right)
        return {"weight_parameters": sum(core.numel() for core in self.cores),
                "multiply_add_flops": flops, "largest_contraction_output_elements": intermediate}

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        if activations.shape[-1] != self.in_features:
            raise ValueError("Input feature width must match the TT-Matrix")
        leading = activations.shape[:-1]
        rows = prod(leading)
        state = activations.reshape(rows, 1, self.in_features, 1)
        prefix, tail = 1, self.in_features
        for n, k, left, right, core in zip(self.output_modes, self.input_modes, self.ranks, self.ranks[1:], self.cores):
            tail //= k
            unfolding = state.reshape(rows, prefix, k, tail, left).permute(0, 1, 3, 4, 2)
            contracted = unfolding.reshape(rows * prefix * tail, left * k) @ core
            state = contracted.reshape(rows, prefix, tail, n, right).permute(0, 1, 3, 2, 4)
            prefix *= n
        output = state.reshape(*leading, self.out_features)
        return output if self.bias is None else output + self.bias
