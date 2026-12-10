"""Tests for whitening, observed activation moments and bounded plan selection."""

from importlib.util import find_spec
import unittest

from scripts.compare_phase45 import frontier
from scripts.plan_phase45 import allocate
from vla_jetson.phase45_data import splits

if find_spec("torch") is not None:
    import torch

    from vla_jetson.activation_svd import activation_factors, activation_transform, covariance_inputs, fit_candidates


class ProtocolTests(unittest.TestCase):
    def test_episode_splits_exclude_earlier_evaluation(self):
        groups = splits()
        self.assertEqual(groups["calibration"], (11, 21, 31, 41))
        self.assertEqual(groups["heldout"], (18, 28, 38, 48))
        values = [episode for group in groups.values() for episode in group]
        self.assertEqual(len(values), len(set(values)))

    def test_four_resource_frontier_preserves_tradeoffs(self):
        small = {"variant": "small", "archive_bytes": 5, "mean_ms": 12, "cuda_allocated_bytes": 7,
                 "demo_rmse": 2, "drift_mae": 3}
        dense = small | {"variant": "dense", "archive_bytes": 8, "mean_ms": 9, "drift_mae": 0}
        worse = small | {"variant": "worse", "cuda_allocated_bytes": 8}
        self.assertEqual(frontier([small, dense, worse]), ["small", "dense"])

    def test_budget_allocator_accounts_for_all_layers(self):
        dense = {"rank": 0, "saved": 0, "score": 0.0}
        opts = {"a": [dense, {"rank": 8, "saved": 100, "score": 2.0}],
                "b": [dense, {"rank": 4, "saved": 100, "score": 1.0},
                      {"rank": 2, "saved": 200, "score": 4.0}]}
        self.assertEqual(allocate(opts, 95, step=50), ({"b": 4}, 100))
        self.assertEqual(allocate(opts, 200, step=50), ({"a": 8, "b": 4}, 200))


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class ActivationSVDTests(unittest.TestCase):
    def test_activation_weighting_keeps_important_direction_at_equal_rank(self):
        weight = torch.diag(torch.tensor([3., 1.], dtype=torch.float64))
        moment = torch.diag(torch.tensor([1., 100.], dtype=torch.float64))
        factors, residual, _ = fit_candidates(weight, moment, [1])
        left, right = factors["weighted"]
        torch.testing.assert_close(left @ right, torch.diag(torch.tensor([0., 1.], dtype=torch.float64)))
        self.assertLess(residual["weighted"]["1"], residual["vanilla"]["1"])
        transform, _ = activation_transform(moment)
        for method, (up, down) in factors.items():
            actual = ((weight - up @ down) @ transform).norm() / (weight @ transform).norm()
            self.assertAlmostEqual(actual.item(), residual[method]["1"], places=11)

    def test_full_rank_inverts_correlated_singular_moment_with_ridge(self):
        weight = torch.tensor([[3., 1.], [-2., 4.], [7., 5.]], dtype=torch.float64)
        moment = torch.tensor([[1., 2.], [2., 4.]], dtype=torch.float64)
        up, down = activation_factors(weight, moment, 2)
        torch.testing.assert_close(up @ down, weight, rtol=1e-10, atol=1e-10)

    def test_hook_collects_uncentered_moment_and_leaves_no_hook(self):
        layer = torch.nn.Linear(2, 1).eval()
        x = torch.tensor([[1., -1.], [2., 3.], [3., 2.]])
        expected = layer(x)
        with covariance_inputs({"unit": layer}) as result:
            torch.testing.assert_close(layer(x), expected)
            layer(2 * x)
        torch.testing.assert_close(result["unit"]["gram"], 5 * x.T @ x)
        self.assertEqual(result["unit"]["rows"], 6)
        self.assertEqual(dict(result["unit"]["calls"]), {3: 2})
        layer(x)
        self.assertEqual(result["unit"]["rows"], 6)
