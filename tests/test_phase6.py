"""Numerical and provenance checks for the LIBERO TensorRT track."""

import importlib.util
import unittest

from scripts.audit_phase6 import is_int8_matrix


class InspectionTests(unittest.TestCase):
    def test_requires_integer_inputs_and_matching_arithmetic(self):
        slot = {"Format/Datatype": "Int8"}
        layer = {"Inputs": [slot, slot], "TacticName": "sm80_xmma_gemm_i8f32_i8i32"}
        self.assertTrue(is_int8_matrix(layer))
        self.assertFalse(is_int8_matrix(layer | {"Inputs": [slot, {"Format/Datatype": "Half"}]}))
        self.assertFalse(is_int8_matrix(layer | {"TacticName": "dequantize_int8_to_half"}))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class GeometryTests(unittest.TestCase):
    def test_fixed_language_padding_and_causal_expert_geometry(self):
        import torch
        from vla_jetson.libero_trt import expert_geometry, pad_language

        tokens, mask = pad_language(torch.tensor([[2, 4]]), torch.tensor([[True, True]]))
        self.assertEqual(tuple(tokens.shape), (1, 48))
        self.assertEqual(int(mask.sum()), 2)
        allowed, pos = expert_geometry(torch.tensor([[True, False, True]]), 2)
        self.assertEqual(allowed.tolist(), [[[True, False, True, True, False], [True, False, True, True, True]]])
        self.assertEqual(pos.tolist(), [[2, 3]])
        self.assertEqual(pos.dtype, torch.int32)


@unittest.skipUnless(importlib.util.find_spec("onnx"), "Requires the isolated ONNX exporter dependency")
class QDQTests(unittest.TestCase):
    def test_per_output_scales_and_explicit_signed_int8_model(self):
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from scripts.quantize_phase6 import per_output_rows, quantize_model

        matrix = np.stack([np.linspace(-0.5, 0.5, 64), np.linspace(-1, 1, 64)] * 32).astype(np.float16)
        encoded, scale = per_output_rows(matrix)
        self.assertEqual(encoded.dtype, np.int8)
        reconstructed = encoded.astype(np.float32) * scale.astype(np.float32)[:, None]
        self.assertLessEqual(np.max(np.abs(matrix - reconstructed)), np.max(scale) / 2 + 0.0001)
        module = "vlm_with_expert.lm_expert.layers.0.mlp.gate_proj"
        weight = f"flow.{module}.weight"
        initializer = numpy_helper.from_array(matrix, weight)
        graph = helper.make_graph([
            helper.make_node("Transpose", [weight], ["wt"], perm=[1, 0]),
            helper.make_node("MatMul", ["input", "wt"], ["output"], name="/gate_proj/MatMul"),
        ], "linear", [helper.make_tensor_value_info("input", TensorProto.FLOAT16, [1, 64])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, 64])], [initializer])
        model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 19)])
        receipt = quantize_model(model, "expert", "selective", {module: 3.0})
        onnx.checker.check_model(model)
        self.assertEqual(receipt["requested"][0]["parameter_count"], 4096)
        self.assertEqual([node.op_type for node in model.graph.node].count("DequantizeLinear"), 2)
        weights = next(node for node in model.graph.node if node.name.endswith("weight_dequantize"))
        self.assertEqual(weights.attribute[0].i, 1)


if __name__ == "__main__":
    unittest.main()
