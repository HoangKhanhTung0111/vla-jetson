"""Inference-only adapters for installed CUDA ATen kernels on the Jetson."""

from math import ceil, prod

import torch
from torch import nn
from torch.nn import functional as F

from .quantization import quantize, unpack_int4
from .smolvla_ptq import PackedLinear, eligible_linears

NATIVE_PLANS = {
    "language-int4": {"language": 4},
    "language-int8": {"language": 8},
    "expert-int4": {"expert": 4},
    "both-int4": {"language": 4, "expert": 4},
    "expert-int8": {"expert": 8},
    "mixed-native": {"language": 8, "expert": 4},
}


def round_up(value: int, multiple: int) -> int:
    return ceil(value / multiple) * multiple


def int4_operator_bytes(codes: torch.Tensor) -> torch.Tensor:
    """Recode symmetric signed INT4 to ATen's offset-eight, high-nibble-first input."""
    if codes.ndim != 2 or codes.shape[-1] % 2:
        raise ValueError("ATen packing needs a 2-D matrix with an even input width")
    unsigned = (codes.to(torch.int16) + 8).to(torch.uint8)
    return (unsigned[:, ::2] << 4) | unsigned[:, 1::2]


class NativeLinear(nn.Module):
    """Replace a verified SmolVLA linear while retaining its dtype metadata interface."""

    def __init__(self, linear: nn.Linear, bits: int, activation_scale: float | None = None):
        super().__init__()
        if linear.weight.device.type != "cuda" or bits not in (4, 8):
            raise ValueError("Native low-bit linear requires CUDA and 4 or 8 weight bits")
        if bits == 8 and not (activation_scale is not None and 0 < activation_scale < float("inf")):
            raise ValueError("Native INT8 requires a positive finite activation scale")
        self.bits = bits
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.input_padding = round_up(self.in_features, 64 if bits == 4 else 16) - self.in_features
        self.output_padding = round_up(self.out_features, 16) - self.out_features
        self.dtype_metadata = torch.empty(linear.weight.shape, device="meta", dtype=linear.weight.dtype)
        target = F.pad(linear.weight.detach(), (0, self.input_padding, 0, self.output_padding))
        if bits == 4:
            quantized = quantize(target, bits=4, axis=0, group_size=64)
            codes = unpack_int4(quantized.payload, target.numel(), signed=True).reshape_as(target)
            packed = torch.ops.aten._convert_weight_to_int4pack(int4_operator_bytes(codes), 2)
            scales = quantized.scales.squeeze(-1).T.contiguous().to(torch.bfloat16)
            operator_scales = torch.stack((scales, torch.zeros_like(scales)), dim=-1)
        else:
            quantized = quantize(target, bits=8, axis=0)
            packed = quantized.payload.reshape_as(target).contiguous()
            operator_scales = quantized.scales.flatten() * activation_scale
        self.register_buffer("operator_weight", packed)
        self.register_buffer("operator_scales", operator_scales)
        self.activation_scale = activation_scale
        self.bias = linear.bias
        self.train(linear.training)

    @property
    def weight(self) -> torch.Tensor:
        # LeRobot attention reads only .weight.dtype for these audited modules.
        # A meta tensor exposes dtype/shape and cannot provide dense CUDA data.
        return self.dtype_metadata

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        shape = inputs.shape[:-1]
        rows = prod(shape)
        inputs = inputs.reshape(rows, self.in_features)
        if self.bits == 4:
            values = F.pad(inputs.to(torch.bfloat16), (0, self.input_padding)).contiguous()
            out = torch.ops.aten._weight_int4pack_mm(values, self.operator_weight, 64, self.operator_scales)
            out = out[:, :self.out_features]
        else:
            row_padding = max(32, round_up(rows, 8)) - rows
            codes = (inputs.float() / self.activation_scale).round().clamp(-127, 127).to(torch.int8)
            codes = F.pad(codes, (0, self.input_padding, 0, row_padding)).contiguous()
            accumulators = torch._int_mm(codes, self.operator_weight.T)
            out = accumulators[:rows, :self.out_features].float() * self.operator_scales[:self.out_features]
        if self.bias is not None:
            out = out.float() + self.bias
        return out.to(self.dtype_metadata.dtype).reshape(*shape, self.out_features)


@torch.no_grad()
def apply_native(policy: nn.Module, plan: str, calibration: dict | None) -> dict:
    total = sum(parameter.numel() for parameter in policy.parameters())
    records = {}
    for name, component, module in list(eligible_linears(policy)):
        if component not in NATIVE_PLANS[plan]:
            continue
        bits = NATIVE_PLANS[plan][component]
        scale = calibration[name]["scale"] if bits == 8 else None
        replacement = NativeLinear(module, bits, scale)
        parent, _, attribute = name.rpartition(".")
        setattr(policy.get_submodule(parent), attribute, replacement)
        records[name] = {
            "bits": bits, "component": component, "weight_parameters": module.weight.numel(),
            "payload_bytes": replacement.operator_weight.numel() * replacement.operator_weight.element_size(),
            "scale_bytes": replacement.operator_scales.numel() * replacement.operator_scales.element_size(),
            "input_padding": replacement.input_padding, "output_padding": replacement.output_padding,
        }
    if not records:
        raise RuntimeError(f"No audited linear modules matched {plan}")
    return {"plan": plan, "total_parameters": total, "layers": records,
            "packed_parameters": sum(item["weight_parameters"] for item in records.values())}


@torch.no_grad()
def stage_dense_weights(policy: nn.Module) -> dict:
    """Restore a compact weight-only archive once and release its packed runtime buffers."""
    replacements = [(name, layer) for name, layer in policy.named_modules() if isinstance(layer, PackedLinear)]
    total_bytes = 0
    for name, packed in replacements:
        if packed.activation_scale is not None:
            raise ValueError("Startup staging supports weight-only archives")
        weight = packed.weight
        dense = nn.Linear(packed.in_features, packed.out_features, packed.bias is not None,
                          device="meta", dtype=weight.dtype)
        dense.weight = nn.Parameter(weight, requires_grad=False)
        dense.bias = packed.bias
        dense.train(packed.training)
        parent, _, attribute = name.rpartition(".")
        setattr(policy.get_submodule(parent), attribute, dense)
        total_bytes += weight.numel() * weight.element_size()
    if not replacements:
        raise RuntimeError("The archive has no packed weights to stage")
    return {"plan": "startup-fp16-staging", "staged_layers": len(replacements), "restored_weight_bytes": total_bytes}
