"""Small one-sided Jacobi SVD written in tensor operations for learning."""

from math import copysign, hypot, sqrt

import torch

from vla_jetson.low_rank import split_svd


@torch.no_grad()
def jacobi_truncated_svd(weight: torch.Tensor, rank: int, *, max_sweeps: int = 60):
    """Orthogonalize the columns with plane rotations and truncate the sorted triplets."""
    if (weight.ndim != 2 or not weight.is_floating_point() or not 1 <= rank <= min(weight.shape)
            or min(weight.shape) > 32 or max_sweeps < 1):
        raise ValueError("Use a floating matrix with 1–32 columns after transposition and a valid rank")
    if weight.device.type != "cpu" or not torch.isfinite(weight).all().item():
        raise ValueError("The educational Jacobi SVD expects finite CPU tensors")
    transposed = weight.shape[0] < weight.shape[1]
    current = (weight.T if transposed else weight).double().clone()
    scale = current.abs().max().item() or 1.0
    current /= scale
    columns = current.shape[1]
    right = torch.eye(columns, dtype=current.dtype)
    tolerance = 16 * torch.finfo(current.dtype).eps
    noise_floor_squared = (tolerance * current.norm().item()) ** 2
    for _ in range(max_sweeps):
        rotations = 0
        for p in range(columns - 1):
            for q in range(p + 1, columns):
                a, b = current[:, p].clone(), current[:, q].clone()
                aa, bb = a.dot(a).item(), b.dot(b).item()
                ab = a.dot(b).item()
                if min(aa, bb) <= noise_floor_squared or abs(ab) <= tolerance * sqrt(aa) * sqrt(bb):
                    continue
                tau = (bb - aa) / (2 * ab)
                t = copysign(1 / (abs(tau) + hypot(1, tau)), tau)
                c = 1 / hypot(1, t)
                s = t * c
                current[:, p], current[:, q] = c * a - s * b, s * a + c * b
                v, w = right[:, p].clone(), right[:, q].clone()
                right[:, p], right[:, q] = c * v - s * w, s * v + c * w
                rotations += 1
        if not rotations:
            break
    else:
        raise RuntimeError("Jacobi rotations did not converge within the requested sweeps")
    values, order = current.norm(dim=0).sort(descending=True)
    safe = torch.where(values == 0, 1, values)
    left = current[:, order] / safe
    right = right[:, order]
    values = values * scale
    return split_svd(right, values, left.T, rank) if transposed else split_svd(left, values, right.T, rank)
