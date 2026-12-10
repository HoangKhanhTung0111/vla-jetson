"""Measure a fixed-shape TensorRT INT8 gate-projection pilot in the full policy."""

import ctypes
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

from vla_jetson.quantization import quantize
from vla_jetson.smolvla_ptq import eligible_linears


def host_array(tensor):
    import numpy as np

    cpu = tensor.detach().contiguous().cpu()
    formats = {torch.int8: np.int8, torch.float32: np.float32}
    payload = ctypes.string_at(cpu.data_ptr(), cpu.numel() * cpu.element_size())
    return np.frombuffer(payload, dtype=formats[cpu.dtype]).reshape(cpu.shape)


class TRTGate(nn.Module):
    rows = 50

    def __init__(self, linear, activation_scale: float):
        super().__init__()
        import numpy as np
        import tensorrt as trt

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bias = linear.bias
        self.dtype_metadata = torch.empty(linear.weight.shape, dtype=linear.weight.dtype, device="meta")
        encoded = quantize(linear.weight, bits=8, axis=0)
        codes = encoded.payload.reshape(self.out_features, self.in_features)
        scale_values = encoded.scales.flatten()
        weights_cpu = host_array(codes)
        scales_cpu = host_array(scale_values)
        activation_cpu = np.asarray(activation_scale, dtype=np.float32)

        self.logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(self.logger)
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        network = builder.create_network(flags)
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 64 << 20)
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        data = network.add_input("x", trt.float32, (self.rows, self.in_features))
        ascale = network.add_constant((), activation_cpu).get_output(0)
        x8 = network.add_quantize(data, ascale, trt.int8).get_output(0)
        restored_x = network.add_dequantize(x8, ascale, trt.float32).get_output(0)
        w8 = network.add_constant(weights_cpu.shape, weights_cpu).get_output(0)
        wscale = network.add_constant(scales_cpu.shape, scales_cpu).get_output(0)
        wdq = network.add_dequantize(w8, wscale, trt.float32)
        wdq.axis = 0
        gemm = network.add_matrix_multiply(restored_x, trt.MatrixOperation.NONE,
                                           wdq.get_output(0), trt.MatrixOperation.TRANSPOSE)
        gemm.get_output(0).name = "y"
        network.mark_output(gemm.get_output(0))
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT could not build the per-channel INT8 pilot")
        payload = bytes(serialized)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(payload)
        self.context = self.engine.create_execution_context()
        self.register_buffer("engine_bytes", torch.frombuffer(bytearray(payload), dtype=torch.uint8))
        inspector = self.engine.create_engine_inspector()
        self.inspection = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
        gemms = [row for row in self.inspection["Layers"] if row.get("LayerType") == "gemm"]
        if not any(sum(item.get("Format/Datatype") == "Int8" for item in row["Inputs"]) >= 2
                   and "i8" in row.get("TacticName", "") for row in gemms):
            raise RuntimeError("The inspected TensorRT tactic did not use INT8 activation and weight inputs")

        # Independent integer oracle for nonzero activations and real model weights.
        generator = torch.Generator(device="cuda").manual_seed(413)
        x = (torch.randint(-60, 61, (self.rows, self.in_features), generator=generator, device="cuda").float()
             + 0.1) * activation_scale
        qx = (x / activation_scale).round().clamp(-128, 127).to(torch.int8)
        qx = nn.functional.pad(qx, (0, 0, 0, (-self.rows) % 8))
        restored = torch._int_mm(qx, codes.T)[:self.rows].float() * (scale_values * activation_scale)
        if self.bias is not None:
            restored = restored + self.bias
        torch.testing.assert_close(self(x), restored.to(self.dtype_metadata.dtype), atol=0.012, rtol=0.006)

    @property
    def weight(self):
        return self.dtype_metadata

    def forward(self, inputs):
        if inputs.numel() != self.rows * self.in_features:
            raise ValueError("The TensorRT pilot expects 50 action tokens per call at batch size one")
        x = inputs.reshape(self.rows, self.in_features).float().contiguous()
        y = torch.empty((self.rows, self.out_features), dtype=torch.float32, device=x.device)
        stream = torch.cuda.current_stream(x.device)
        if not self.context.set_tensor_address("x", x.data_ptr()) or not self.context.set_tensor_address("y", y.data_ptr()):
            raise RuntimeError("TensorRT could not bind the Torch CUDA buffers")
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT gate enqueue failed")
        if self.bias is not None:
            y = y + self.bias
        return y.to(self.dtype_metadata.dtype).reshape(*inputs.shape[:-1], self.out_features)


def main() -> None:
    # Add only the system distribution directory at the end, leaving the pinned Torch and NumPy first.
    sys.path.append("/usr/lib/python3.10/dist-packages")
    from vla_jetson import native_ptq, smolvla_benchmark

    records = {}

    @torch.no_grad()
    def install(policy, plan, calibration):
        if plan != "expert-int8":
            raise ValueError("Use --native-plan expert-int8 for this TensorRT gate pilot")
        total = sum(param.numel() for param in policy.parameters())
        for name, component, module in list(eligible_linears(policy)):
            if component != "expert" or not name.endswith(".mlp.gate_proj"):
                continue
            replacement = TRTGate(module, calibration[name]["scale"])
            parent, _, attribute = name.rpartition(".")
            setattr(policy.get_submodule(parent), attribute, replacement)
            records[name] = {"inspection": replacement.inspection, "weight_parameters": module.weight.numel(),
                             "engine_bytes": replacement.engine_bytes.numel()}
        if not records:
            raise RuntimeError("No expert gate projections were located")
        return {"plan": "tensorrt-int8-expert-gates", "total_parameters": total, "layers": records,
                "packed_parameters": sum(layer["weight_parameters"] for layer in records.values())}

    with patch.object(native_ptq, "apply_native", install):
        smolvla_benchmark.main()


if __name__ == "__main__":
    main()
