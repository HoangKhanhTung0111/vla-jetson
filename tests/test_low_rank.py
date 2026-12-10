"""Numerical checks for SVD factors and direct tensor train inference."""

from importlib.util import find_spec
import unittest

if find_spec("torch") is not None:
    import torch
    from torch.nn import functional as F

    from scripts.educational_jacobi_svd import jacobi_truncated_svd
    from vla_jetson.low_rank import FactorizedLinear, budget_rank, truncated_svd, weight_cost
    from vla_jetson.tensor_train import TTMatrixLinear, matrix_cores, reconstruct_tt, tt_svd


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class LowRankTests(unittest.TestCase):
    def test_educational_jacobi_matches_rank_truncation_on_rectangular_matrix(self):
        generator = torch.Generator().manual_seed(51)
        weight = torch.randn(4, 7, generator=generator, dtype=torch.float64)
        left, right = jacobi_truncated_svd(weight, 2)
        oracle_left, oracle_right = truncated_svd(weight, 2)
        torch.testing.assert_close(left @ right, oracle_left @ oracle_right, atol=1e-10, rtol=1e-10)
        left, right = jacobi_truncated_svd(weight.T, 4)
        torch.testing.assert_close(left @ right, weight.T)
        rank_one = torch.arange(1, 8, dtype=torch.float64).outer(torch.arange(1, 8, dtype=torch.float64))
        left, right = jacobi_truncated_svd(rank_one, 1)
        torch.testing.assert_close(left @ right, rank_one)

    def test_svd_known_spectrum_and_tail_error(self):
        weight = torch.tensor([[0., 4., 0.], [0., 0., -2.], [1., 0., 0.], [0., 0., 0.]], dtype=torch.float64)
        for rank, residual in ((1, 5 ** 0.5), (2, 1), (3, 0)):
            up, down = truncated_svd(weight, rank)
            self.assertEqual(up.shape, (4, rank))
            self.assertEqual(down.shape, (rank, 3))
            self.assertAlmostEqual((weight - up @ down).norm().item(), residual, places=12)
        with self.assertRaisesRegex(ValueError, "Rank"):
            truncated_svd(weight, 4)

    def test_factorized_forward_keeps_bias_only_on_second_map(self):
        generator = torch.Generator().manual_seed(9)
        weight = torch.randn(8, 7, generator=generator)
        x = torch.randn(3, 2, 7, generator=generator)
        bias = torch.randn(8, generator=generator)
        up, down = truncated_svd(weight, 3)
        model = FactorizedLinear(up, down, bias)
        torch.testing.assert_close(model(x), F.linear(x, up @ down, bias), atol=2e-6, rtol=2e-6)
        self.assertEqual(set(model.state_dict()), {"up", "down", "bias"})
        self.assertEqual(sum(p.numel() for p in model.parameters()), 53)

    def test_break_even_rank_and_flop_bookkeeping(self):
        r = budget_rank(720, 2048, 0.5)
        self.assertEqual(r, 264)
        self.assertLess(weight_cost(720, 2048, r)["weight_parameters"], weight_cost(720, 2048)["weight_parameters"])
        self.assertEqual(weight_cost(720, 2048, r, 50)["multiply_add_flops"], 73_075_200)
        with self.assertRaisesRegex(ValueError, "budget"):
            budget_rank(1, 1, 0.5)

    def test_tt_tensor_and_matrix_contraction_with_non_square_modes(self):
        gen = torch.Generator().manual_seed(41)
        tensor = torch.randn((2, 3, 4), generator=gen, dtype=torch.float64)
        cores = tt_svd(tensor, 20)
        torch.testing.assert_close(reconstruct_tt(cores), tensor)
        self.assertLess((reconstruct_tt(tt_svd(tensor, 1)) - tensor).norm(), tensor.norm())
        matrix = torch.randn((12, 15), generator=gen, dtype=torch.float64)
        x = torch.randn((2, 4, 15), generator=gen, dtype=torch.float64)
        bias = torch.randn(12, generator=gen, dtype=torch.float64)
        tt = TTMatrixLinear(matrix_cores(matrix, (2, 3, 2), (3, 5, 1), 20), bias)
        torch.testing.assert_close(tt(x), F.linear(x, matrix, bias))
        self.assertEqual(tt.cost(8)["weight_parameters"], sum(p.numel() for p in tt.cores))
        with self.assertRaisesRegex(ValueError, "mode products"):
            matrix_cores(matrix, (4, 4), (3, 5), 2)

    def test_tt_direct_rank_one_known_answer(self):
        a = torch.tensor([[1., 2.], [3., 4.]])
        b = torch.tensor([[5., 6., 7.], [8., 9., 10.]])
        tt = TTMatrixLinear([a[None, :, :, None], b[None, :, :, None]])
        x = torch.tensor([1., 0., -1., 0., 2., 3.])
        torch.testing.assert_close(tt(x), F.linear(x, torch.kron(a, b)))
        self.assertEqual(tt.cost(1), {"weight_parameters": 10, "multiply_add_flops": 48,
                                      "largest_contraction_output_elements": 6})
