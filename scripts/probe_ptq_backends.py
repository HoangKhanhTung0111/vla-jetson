"""Probe installed CPU/CUDA kernels with isolated, known-answer matrix examples."""

import argparse
import importlib.util
import json
import platform
from pathlib import Path

import torch
from torch import nn

from vla_jetson.quantization import dequantize, quantize


def probe() -> dict:
    torch.manual_seed(7)
    torch.set_num_threads(1)
    result = {
        "architecture": platform.machine(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "optional_packages": {name: importlib.util.find_spec(name) is not None for name in ("torchao", "bitsandbytes", "tensorrt")},
        "quantized_cpu_engines": torch.backends.quantized.supported_engines,
    }
    if "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
        model = nn.Sequential(nn.Linear(64, 32)).eval()
        inputs = torch.randn(32, 64)
        with torch.inference_mode():
            reference = model(inputs)
            try:
                dynamic = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
                known = dynamic(inputs)
                encoded = quantize(model[0].weight, bits=8, axis=0)
                custom = nn.functional.linear(inputs, dequantize(encoded), model[0].bias)
                result["qnnpack"] = {"executed": True, "weight_dtype": str(dynamic[0].weight().dtype),
                                     "dynamic_int8_mae": (known - reference).abs().mean().item(),
                                     "custom_weight_qdq_mae": (custom - reference).abs().mean().item()}
            except RuntimeError as error:
                result["qnnpack"] = {"executed": False, "error": str(error)}
    if torch.cuda.is_available():
        result["compute_capability"] = list(torch.cuda.get_device_capability())
        for rows in (16, 32):
            left = torch.randint(-7, 8, (rows, 128), dtype=torch.int8, device="cuda")
            right = torch.randint(-7, 8, (64, 128), dtype=torch.int8, device="cuda").T
            key = f"cuda_int_mm_m{rows}"
            try:
                actual = torch._int_mm(left, right)
                expected = left.cpu().int() @ right.cpu().int()
                torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
                result[key] = {"executed": True, "accumulator_dtype": str(actual.dtype), "matches_cpu": True}
            except (AttributeError, RuntimeError) as error:
                result[key] = {"executed": False, "error": str(error)}

        try:
            codes = torch.full((32, 64), 0x88, dtype=torch.uint8, device="cuda")
            weights = torch.ops.aten._convert_weight_to_int4pack(codes, 2)
            packed_scale_and_zero = torch.zeros((2, 32, 2), dtype=torch.bfloat16, device="cuda")
            packed_scale_and_zero[..., 0] = 1
            x = torch.ones((32, 128), dtype=torch.bfloat16, device="cuda")
            y = torch.ops.aten._weight_int4pack_mm(x, weights, 64, packed_scale_and_zero)
            result["aten_int4"] = {"executed": True, "zero_weight_check": bool((y == 0).all()),
                                   "output_dtype": str(y.dtype)}
        except (AttributeError, RuntimeError) as error:
            result["aten_int4"] = {"executed": False, "error": str(error)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(probe(), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
