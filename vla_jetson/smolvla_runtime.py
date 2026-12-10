"""Inspect checkpoint storage and instrument the pinned LeRobot policy."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
import json
from math import prod
from time import perf_counter_ns
from unittest.mock import patch


def checkpoint_storage(path) -> dict:
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= 10_000_000:
            raise ValueError("Unexpected safetensors header size")
        entries = json.loads(stream.read(length))
    groups = defaultdict(lambda: {"tensors": 0, "elements": 0, "bytes": 0})
    for name, entry in entries.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        group = groups[entry["dtype"]]
        group["tensors"] += 1
        group["elements"] += prod(entry["shape"])
        group["bytes"] += end - start
    if sum(group["bytes"] for group in groups.values()) + length + 8 != path.stat().st_size:
        raise ValueError("Safetensors header and file size disagree")
    return dict(groups)


def tensor_dtypes(torch, value) -> list[str]:
    if torch.is_tensor(value):
        return [str(value.dtype)]
    if isinstance(value, dict):
        values = value.values()
    elif isinstance(value, (tuple, list)):
        values = value
    else:
        return []
    return sorted({dtype for item in values for dtype in tensor_dtypes(torch, item)})


@contextmanager
def observe_dtypes(torch, policy):
    core = policy.model
    backbone = core.vlm_with_expert
    vlm = backbone.get_vlm_model()
    modules = {
        "vision_patch_projection": vlm.vision_model.embeddings.patch_embedding,
        "backbone_first_query": vlm.text_model.layers[0].self_attn.q_proj,
        "expert_first_query": backbone.lm_expert.layers[0].self_attn.q_proj,
        "state_projection": core.state_proj,
        "action_input_projection": core.action_in_proj,
        "action_output_projection": core.action_out_proj,
    }
    observations = {}
    with ExitStack() as cleanup:
        for name, module in modules.items():
            def record(layer, args, output, name=name):
                row = observations.setdefault(name, {"inputs": [], "outputs": [], "calls": 0})
                row["inputs"] = sorted(set(row["inputs"] + tensor_dtypes(torch, args)))
                row["outputs"] = sorted(set(row["outputs"] + tensor_dtypes(torch, output)))
                row["calls"] += 1

            cleanup.callback(module.register_forward_hook(record).remove)
        yield observations


@contextmanager
def profile_stages(torch, policy):
    """Record synchronized, non-overlapping stage spans plus nested image events."""
    core = policy.model
    backbone = core.vlm_with_expert
    rows = []
    images = []

    def timed(name, original, *args, **kwargs):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start = perf_counter_ns()
        first.record()
        value = original(*args, **kwargs)
        last.record()
        torch.cuda.synchronize()
        rows.append({
            "stage": name, "cuda_elapsed_ms": first.elapsed_time(last),
            "host_elapsed_ms": (perf_counter_ns() - start) / 1_000_000,
            "allocated_before_bytes": before, "allocated_after_bytes": torch.cuda.memory_allocated(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "output_dtypes": tensor_dtypes(torch, value),
        })
        return value

    prefix, denoise, forward, image = core.embed_prefix, core.denoise_step, backbone.forward, backbone.embed_image

    def embed_image(*args, **kwargs):
        first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        first.record()
        result = image(*args, **kwargs)
        last.record()
        images.append((first, last))
        return result

    def run_forward(*args, **kwargs):
        if kwargs.get("fill_kv_cache"):
            return timed("prefix_kv_cache", forward, *args, **kwargs)
        return forward(*args, **kwargs)

    with ExitStack() as cleanup:
        cleanup.enter_context(patch.object(core, "embed_prefix", lambda *a, **kw: timed("prefix_embeddings", prefix, *a, **kw)))
        cleanup.enter_context(patch.object(core, "denoise_step", lambda *a, **kw: timed("denoise_step", denoise, *a, **kw)))
        cleanup.enter_context(patch.object(backbone, "forward", run_forward))
        cleanup.enter_context(patch.object(backbone, "embed_image", embed_image))
        yield rows, images
