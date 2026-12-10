"""Verify PTQ numerics and packed model behavior with small deterministic tensors."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

if importlib.util.find_spec("torch") is not None:
    import torch
    from torch import nn

    from vla_jetson.quantization import dequantize, pack_int4, quantize, unpack_int4
    from vla_jetson.smolvla_ptq import PackedLinear, apply_ptq, observe_activation_ranges, read_archive, write_archive


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the existing PyTorch environment")
class QuantizationTests(unittest.TestCase):
    def test_nibble_order_sign_and_odd_tail(self):
        codes = torch.tensor([-8, 7, -1], dtype=torch.int8)
        packed = pack_int4(codes, signed=True)
        self.assertEqual(packed.tolist(), [0x78, 0x0F])
        self.assertTrue(torch.equal(unpack_int4(packed, 3, signed=True), codes))
        unsigned = torch.tensor([15, 0, 10], dtype=torch.uint8)
        self.assertTrue(torch.equal(unpack_int4(pack_int4(unsigned, signed=False), 3, signed=False), unsigned))
        self.assertEqual(pack_int4(torch.tensor([7], dtype=torch.uint8), signed=True).tolist(), [7])
        with self.assertRaises(ValueError):
            pack_int4(torch.tensor([8]), signed=True)
        with self.assertRaises(ValueError):
            unpack_int4(packed, 1, signed=True)

    def test_symmetric_bounds_and_reconstruction_error(self):
        values = torch.tensor([-7, -2.4, 0, 1.2, 7], dtype=torch.float32)
        for bits in (4, 8):
            with self.subTest(bits=bits):
                encoded = quantize(values, bits=bits)
                self.assertLessEqual((dequantize(encoded) - values).abs().max().item(), encoded.scales.item() / 2)
                self.assertIsNone(encoded.zero_points)
        self.assertEqual(quantize(values, bits=4).payload.numel(), 3)
        self.assertEqual(quantize(values, bits=8).payload.dtype, torch.int8)

    def test_affine_matches_torch_reference_and_constant_groups(self):
        values = torch.tensor([-2.0, -0.4, 0, 1.36, 3])
        encoded = quantize(values, bits=8, symmetric=False)
        oracle = torch.quantize_per_tensor(values, encoded.scales.item(), encoded.zero_points.item(), torch.quint8)
        self.assertTrue(torch.equal(encoded.payload.flatten(), oracle.int_repr()))
        torch.testing.assert_close(dequantize(encoded), oracle.dequantize())
        for value in (0.0, 5.0, -5.0):
            source = torch.full((3,), value)
            torch.testing.assert_close(dequantize(quantize(source, bits=4, symmetric=False)), source)

    def test_channel_group_axis_and_tail(self):
        values = torch.tensor([[-7, -1, 0, 0.2, 0.4], [-70, -10, 0, 2, 4]])
        per_tensor = dequantize(quantize(values, bits=4))
        encoded = quantize(values, bits=4, axis=0, group_size=3)
        grouped = dequantize(encoded)
        self.assertEqual(grouped.shape, values.shape)
        self.assertEqual(encoded.scales.shape, (2, 2, 1))
        self.assertEqual(encoded.payload.numel(), 6)
        self.assertLess((grouped - values).square().mean(), (per_tensor - values).square().mean())
        channels_last = quantize(values.T, bits=4, axis=-1, group_size=3)
        torch.testing.assert_close(dequantize(channels_last), grouped.T)
        one_scale_per_row = quantize(values, bits=8, axis=0)
        self.assertEqual(one_scale_per_row.scales.shape, (2, 1, 1))

    def test_rejects_invalid_inputs(self):
        for value, settings in ((torch.tensor([float("nan")]), {"bits": 8}),
                                (torch.ones(2), {"bits": 3}), (torch.ones(2), {"bits": 8, "axis": 1}),
                                (torch.ones(2), {"bits": 4, "group_size": 0})):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                quantize(value, **settings)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the existing PyTorch environment")
class LinearPTQTests(unittest.TestCase):
    def make_policy(self):
        with torch.random.fork_rng():
            torch.manual_seed(9)
            policy = nn.Module()
            policy.model = nn.Module()
            policy.model.state_proj = nn.Linear(5, 3)
            policy.unselected = nn.Linear(5, 5)
            return policy.eval()

    def test_packed_linear_matches_dense_fake_quantization_and_archive_roundtrip(self):
        base, fake = self.make_policy(), self.make_policy()
        plan = apply_ptq(base, "w4a16", group_size=4)
        fake_plan = apply_ptq(fake, "fake-w4a16", group_size=4)
        self.assertEqual(plan["packed_parameters"], 15)
        self.assertEqual(fake_plan["packed_parameters"], 0)
        self.assertIsInstance(base.model.state_proj, PackedLinear)
        self.assertIsInstance(base.unselected, nn.Linear)
        self.assertNotIn("model.state_proj.weight", base.state_dict())
        inputs = torch.ones(2, 5)
        torch.testing.assert_close(base.model.state_proj(inputs), fake.model.state_proj(inputs), atol=0, rtol=0)
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "policy.pt"
            info = write_archive(base, archive, plan, None)
            self.assertEqual(info["bytes"], archive.stat().st_size)
            target = self.make_policy()
            read_archive(target, archive, apply_ptq(target, "w4a16", 4), None)
            torch.testing.assert_close(target.model.state_proj(inputs), base.model.state_proj(inputs), atol=0, rtol=0)

    def test_observer_and_w8a8_qdq(self):
        policy = self.make_policy()
        inputs = torch.tensor([[2.0, -1.3, 0.9, 0, 0.125]])
        with observe_activation_ranges(policy) as stats:
            policy.model.state_proj(inputs)
        self.assertEqual(stats["model.state_proj"][0], 1)
        self.assertEqual(stats["model.state_proj"][1].item(), 2)
        apply_ptq(policy, "w8a8-qdq", 64, {"model.state_proj": {"scale": 0.01}})
        layer = policy.model.state_proj
        oracle = (inputs / 0.01).round().clamp(-127, 127) * 0.01
        torch.testing.assert_close(layer(inputs), nn.functional.linear(oracle, layer.weight, layer.bias))
