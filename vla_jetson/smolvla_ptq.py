"""Pack SmolVLA linear weights and optionally simulate static INT8 activations."""

from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from .quantization import QuantizedTensor, dequantize, quantize
from .smolvla_assets import sha256

COMPONENTS = ("vision", "language", "expert", "projections")
PLANS = {
    "w8a16": dict.fromkeys(COMPONENTS, 8),
    "w4a16": dict.fromkeys(COMPONENTS, 4),
    "fake-w4a16": dict.fromkeys(COMPONENTS, 4),
    **{f"{component}-w4a16": {component: 4} for component in COMPONENTS},
    "selective": {"vision": 4, "language": 8},
    "w8a8-qdq": dict.fromkeys(COMPONENTS, 8),
}


def component_for(name: str) -> str | None:
    if name.startswith("model.vlm_with_expert.vlm."):
        parts = name.split(".")
        if "vision_model" in parts or "connector" in parts:
            return "vision"
        if "text_model" in parts:
            return "language"
    if name.startswith("model.vlm_with_expert.lm_expert."):
        return "expert"
    if name.removeprefix("model.") in {
        "state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out",
    }:
        return "projections"
    return None


class PackedLinear(nn.Module):
    """Use low-bit resident buffers and materialize weights for ordinary floating-point linear."""

    def __init__(self, linear: nn.Linear, weight: QuantizedTensor, activation_scale: float | None = None):
        super().__init__()
        self.spec = weight.spec
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.compute_dtype = linear.weight.dtype
        self.register_buffer("packed_weight", weight.payload)
        self.register_buffer("weight_scales", weight.scales)
        self.register_buffer("weight_zero_points", weight.zero_points)
        self.register_buffer("activation_scale", None if activation_scale is None else torch.tensor(
            activation_scale, dtype=torch.float32, device=linear.weight.device,
        ))
        self.bias = linear.bias
        self.train(linear.training)

    def materialize(self, reason: str) -> torch.Tensor:
        return dequantize(QuantizedTensor(self.spec, self.packed_weight, self.weight_scales,
                                         self.weight_zero_points), self.compute_dtype)

    @property
    def weight(self) -> torch.Tensor:
        # Some LeRobot paths read weight.dtype directly. Preserve ordinary Tensor semantics.
        return self.materialize("weight_attribute")

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        if self.activation_scale is not None:
            codes = (activations.float() / self.activation_scale).round().clamp(-127, 127).to(torch.int8)
            activations = (codes.float() * self.activation_scale).to(activations.dtype)
        return F.linear(activations, self.materialize("forward"), self.bias)


def eligible_linears(policy: nn.Module):
    for name, module in policy.named_modules():
        component = component_for(name)
        if component is not None and type(module) is nn.Linear:
            yield name, component, module


@contextmanager
def observe_activation_ranges(policy: nn.Module):
    """Watch eligible linear inputs without using any targets or persistent evaluation state."""
    observed = {}
    with ExitStack() as cleanup:
        for name, _, layer in eligible_linears(policy):
            def read(module, args, name=name):
                extent = args[0].detach().abs().amax().float()
                count, maximum = observed.get(name, (0, extent))
                observed[name] = (count + 1, torch.maximum(maximum, extent))

            cleanup.callback(layer.register_forward_pre_hook(read).remove)
        yield observed


@torch.no_grad()
def apply_ptq(policy: nn.Module, plan: str, group_size: int, calibration: dict | None = None) -> dict:
    total = sum(p.numel() for p in policy.parameters())
    all_parameters = {id(parameter): parameter.numel() for parameter in policy.parameters()}
    owners: dict[int, int] = {}
    for _, parameter in policy.named_parameters(remove_duplicate=False):
        owners[id(parameter)] = owners.get(id(parameter), 0) + 1
    candidates, changes, skipped = list(eligible_linears(policy)), {}, {}
    for name, component, layer in candidates:
        bits = PLANS[plan].get(component)
        if bits is None:
            continue
        weight_id = id(layer.weight)
        if owners[weight_id] > 1:
            skipped[name] = "shared weight"
            continue
        scale = None
        if plan == "w8a8-qdq":
            if name not in calibration:
                skipped[name] = "not observed during activation calibration"
                continue
            scale = calibration[name]["scale"]
        value = quantize(layer.weight, bits=bits, axis=0, group_size=group_size)
        changes[name] = {
            "component": component, "spec": asdict(value.spec), "weight_parameters": all_parameters[weight_id],
            "payload_bytes": value.payload.numel() * value.payload.element_size(),
            "scale_bytes": value.scales.numel() * value.scales.element_size(),
        }
        if plan == "fake-w4a16":
            layer.weight.copy_(dequantize(value, layer.weight.dtype))
        else:
            parent, _, attribute = name.rpartition(".")
            setattr(policy.get_submodule(parent), attribute, PackedLinear(layer, value, scale))
    if not changes:
        raise RuntimeError(f"No eligible weights were found for {plan}")
    affected = sum(layer["weight_parameters"] for layer in changes.values())
    return {
        "plan": plan, "group_size": group_size, "total_parameters": total,
        "numerically_quantized_parameters": affected,
        "packed_parameters": 0 if plan == "fake-w4a16" else affected,
        "payload_bytes": 0 if plan == "fake-w4a16" else sum(layer["payload_bytes"] for layer in changes.values()),
        "weight_scale_bytes": 0 if plan == "fake-w4a16" else sum(layer["scale_bytes"] for layer in changes.values()),
        "layers": changes, "skipped": skipped,
        "compute": "fp16 dense linear under CUDA autocast",
        "activations": "static INT8 quantize-dequantize" if plan == "w8a8-qdq" else "floating point",
    }


def write_archive(policy: nn.Module, path: Path, preparation: dict, calibration: dict | None) -> dict:
    torch.save({"version": 1, "state_dict": policy.state_dict(), "preparation": preparation,
                "calibration": calibration}, path)
    return {"filename": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}


def read_archive(policy: nn.Module, path: Path, preparation: dict, calibration: dict | None) -> None:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["version"] != 1 or saved["preparation"] != preparation or saved["calibration"] != calibration:
        raise ValueError("The packed state does not match this preparation and calibration")
    policy.load_state_dict(saved["state_dict"], strict=True)


@contextmanager
def profile_materialization(policy: nn.Module):
    """Collect CUDA event spans in a separate inference, outside timed benchmark runs."""
    events = []
    with ExitStack() as cleanup:
        for name, module in policy.named_modules():
            if isinstance(module, PackedLinear):
                def record(reason, original=module.materialize, name=name):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    result = original(reason)
                    end.record()
                    events.append((name, reason, start, end))
                    return result

                cleanup.enter_context(patch.object(module, "materialize", record))
        yield events
