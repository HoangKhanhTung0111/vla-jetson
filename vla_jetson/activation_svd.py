"""Regularized activation-weighted SVD with direct FP16 factors."""

from collections import Counter
from contextlib import contextmanager, ExitStack
from math import sqrt

import torch

from .low_rank import reduced_svd, split_svd


RIDGE = 0.001
ROWS_PER_CALL = 128


@contextmanager
def covariance_inputs(modules):
    """Sample deterministic token rows and accumulate the uncentered second moment."""
    stats = {}
    with ExitStack() as stack:
        for name, layer in modules.items():
            def collect(module, args, name=name):
                values = args[0].detach().reshape(-1, module.in_features)
                rows, width = values.shape
                if name not in stats:
                    stats[name] = {"gram": torch.zeros(width, width, dtype=torch.float32, device=values.device),
                                   "rows": 0, "calls": Counter()}
                item = stats[name]
                kept = min(rows, ROWS_PER_CALL)
                if kept < rows:
                    shift = sum(item["calls"].values()) % rows
                    index = (torch.arange(kept, device=values.device) * rows // kept + shift) % rows
                    values = values.index_select(0, index)
                values = values.float()
                item["gram"].addmm_(values.T, values)
                item["calls"][rows] += 1
                item["rows"] += kept

            stack.callback(layer.register_forward_pre_hook(collect).remove)
        yield stats


def activation_transform(moment: torch.Tensor, ridge: float = RIDGE) -> tuple[torch.Tensor, float]:
    if (moment.ndim != 2 or moment.shape[0] != moment.shape[1] or moment.shape[0] == 0
            or ridge <= 0 or not torch.isfinite(moment).all().item()):
        raise ValueError("Expected a finite square moment matrix and positive regularization")
    scale = max(moment.diagonal().mean().item(), torch.finfo(moment.dtype).eps)
    penalty = ridge * scale
    stabilized = (moment + moment.T) * 0.5
    stabilized.diagonal().add_(penalty)
    return torch.linalg.cholesky(stabilized), penalty


def undo_transform(up, down, transform):
    right = torch.linalg.solve_triangular(transform.T, down.T.contiguous(), upper=True).T
    # Balance the latent directions before casting to the runtime dtype.
    eps = torch.finfo(right.dtype).eps
    balance = (right.norm(dim=1).clamp_min(eps) / up.norm(dim=0).clamp_min(eps)).sqrt()
    return up * balance, right / balance[:, None]


def activation_factors(weight: torch.Tensor, moment: torch.Tensor, rank: int, ridge: float = RIDGE):
    transform, _ = activation_transform(moment, ridge)
    return undo_transform(*split_svd(*reduced_svd(weight @ transform), rank), transform)


def fit_candidates(weight: torch.Tensor, moment: torch.Tensor, ranks: list[int], *, vanilla: bool = True):
    """Return nested factors and exact residuals in the regularized activation norm."""
    transform, ridge = activation_transform(moment)
    u, s, vh = reduced_svd(weight @ transform)
    energies = s.double().square()
    total = max(energies.sum().item(), torch.finfo(torch.float64).tiny)
    errors = {"weighted": {str(r): sqrt(energies[r:].sum().item() / total) for r in ranks}}
    factors = {"weighted": undo_transform(*split_svd(u, s, vh, max(ranks)), transform)}
    if vanilla:
        u, s, vh = reduced_svd(weight)
        tail_rows = (vh @ transform).square().sum(dim=1).double() * s.double().square()
        errors["vanilla"] = {str(r): sqrt(tail_rows[r:].sum().item() / total) for r in ranks}
        factors["vanilla"] = split_svd(u, s, vh, max(ranks))
    return factors, errors, ridge
