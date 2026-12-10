"""Educational affine quantization using ordinary PyTorch tensor operations."""

from dataclasses import dataclass
from math import ceil, prod

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class QuantSpec:
    bits: int
    shape: tuple[int, ...]
    axis: int | None
    width: int
    group_size: int
    symmetric: bool


@dataclass(frozen=True)
class QuantizedTensor:
    spec: QuantSpec
    payload: torch.Tensor
    scales: torch.Tensor
    zero_points: torch.Tensor | None


def pack_int4(codes: torch.Tensor, *, signed: bool) -> torch.Tensor:
    """Store the first code in the low nibble and the second in the high nibble."""
    minimum, maximum = (-8, 7) if signed else (0, 15)
    if codes.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError("INT4 codes require an integer tensor")
    checked = codes.to(torch.int16) if codes.dtype == torch.uint8 else codes
    if torch.any((checked < minimum) | (checked > maximum)):
        raise ValueError("Invalid INT4 codes")
    return _pack_nibbles(codes)


def _pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    nibbles = codes.flatten().to(torch.uint8) & 15
    if nibbles.numel() % 2:
        nibbles = F.pad(nibbles, (0, 1))
    return nibbles[::2] | (nibbles[1::2] << 4)


def unpack_int4(payload: torch.Tensor, count: int, *, signed: bool) -> torch.Tensor:
    if payload.dtype != torch.uint8 or count < 0 or payload.numel() != ceil(count / 2):
        raise ValueError("INT4 payload length or dtype disagrees with the logical count")
    nibbles = torch.stack((payload.flatten() & 15, payload.flatten() >> 4), dim=-1).flatten()[:count]
    return (nibbles ^ 8).to(torch.int8) - 8 if signed else nibbles


def quantize(
    tensor: torch.Tensor, *, bits: int, symmetric: bool = True,
    axis: int | None = None, group_size: int | None = None,
) -> QuantizedTensor:
    """Reduce within groups along each flattened channel, or across the whole tensor."""
    if bits not in (4, 8) or (group_size is not None and group_size < 1):
        raise ValueError("Use 4 or 8 bits and a positive group size")
    if not tensor.is_floating_point() or not tensor.numel() or not torch.isfinite(tensor).all():
        raise ValueError("Quantization requires a nonempty floating-point tensor with finite values")
    if axis is not None and not -tensor.ndim <= axis < tensor.ndim:
        raise ValueError("Channel axis is out of range")
    axis = axis % tensor.ndim if axis is not None else None
    if axis is None:
        rows = tensor.reshape(1, -1)
    else:
        rows = tensor.movedim(axis, 0).reshape(tensor.shape[axis], -1)
    width = rows.shape[1]
    size = min(group_size, width) if group_size is not None else width
    groups = ceil(width / size)
    values = F.pad(rows.detach().float(), (0, groups * size - width)).reshape(rows.shape[0], groups, size)

    if symmetric:
        maximum = (1 << (bits - 1)) - 1
        minimum = -maximum
        extent = values.abs().amax(dim=-1, keepdim=True)
        scales = torch.where(extent > 0, extent / maximum, 1.0)
        zero_points = None
        shifted = values / scales
    else:
        minimum, maximum = 0, (1 << bits) - 1
        low = values.amin(dim=-1, keepdim=True).clamp_max(0)
        high = values.amax(dim=-1, keepdim=True).clamp_min(0)
        scales = torch.where(high > low, high / maximum - low / maximum, 1.0)
        zero_points = (-low / scales).round().clamp(minimum, maximum).to(torch.uint8)
        shifted = values / scales + zero_points
    codes = shifted.round().clamp(minimum, maximum).to(torch.int8 if symmetric else torch.uint8)
    spec = QuantSpec(bits, tuple(tensor.shape), axis, width, size, symmetric)
    payload = _pack_nibbles(codes) if bits == 4 else codes
    return QuantizedTensor(spec, payload, scales, zero_points)


def dequantize(quantized: QuantizedTensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    spec = quantized.spec
    payload = quantized.payload
    if spec.bits == 4:
        payload = unpack_int4(payload, prod(quantized.scales.shape) * spec.group_size, signed=spec.symmetric)
    values = payload.reshape(*quantized.scales.shape[:-1], spec.group_size).float()
    if quantized.zero_points is not None:
        values = values - quantized.zero_points
    rows = (values * quantized.scales).flatten(start_dim=1)[:, :spec.width].to(dtype)
    if spec.axis is None:
        return rows.reshape(spec.shape)
    channel_first = (spec.shape[spec.axis], *spec.shape[:spec.axis], *spec.shape[spec.axis + 1:])
    return rows.reshape(channel_first).movedim(0, spec.axis).contiguous()
