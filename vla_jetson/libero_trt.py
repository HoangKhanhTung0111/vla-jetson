"""SmolVLA TensorRT component boundaries and CUDA buffer binding."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from .libero_assets import WEIGHTS_SHA


LANGUAGE_LENGTH = 48


def tensorrt():
    # Keep the pinned virtual environment ahead of JetPack's installed Python bindings.
    system = "/usr/lib/python3.10/dist-packages"
    if system not in sys.path:
        sys.path.append(system)
    import tensorrt as trt

    return trt


def pad_language(tokens, mask):
    if tokens.shape != mask.shape or tokens.shape[-1] > LANGUAGE_LENGTH:
        raise ValueError("Invalid LIBERO token shape for the TensorRT profile")
    width = LANGUAGE_LENGTH - tokens.shape[-1]
    return F.pad(tokens, (0, width)), F.pad(mask, (0, width), value=False)


def cache_names(flow):
    return tuple(f"{kind}_{index:02}" for index in range(flow.vlm_with_expert.num_vlm_layers)
                 for kind in ("key", "value"))


class Vision(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow

    def forward(self, pixels):
        return self.flow.vlm_with_expert.embed_image(pixels)


class Prefix(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        self.layers = flow.vlm_with_expert.num_vlm_layers

    def forward(self, embeddings, allowed, positions):
        _, cache = self.flow.vlm_with_expert.forward(attention_mask=allowed, position_ids=positions,
                                                    inputs_embeds=[embeddings, None], use_cache=True,
                                                    fill_kv_cache=True)
        return tuple(cache[index][kind] for index in range(self.layers) for kind in ("key_states", "value_states"))


class Expert(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        self.layers = flow.vlm_with_expert.num_vlm_layers

    def forward(self, latent, time_embedding, allowed, positions, *kv):
        flow = self.flow
        action = flow.action_in_proj(latent)
        time_embedding = time_embedding[:, None, :].expand_as(action)
        suffix = flow.action_time_mlp_out(F.silu(flow.action_time_mlp_in(torch.cat((action, time_embedding), dim=2))))
        cache = {i: {"key_states": kv[2 * i], "value_states": kv[2 * i + 1]} for i in range(self.layers)}
        embeddings, _ = flow.vlm_with_expert.forward(
            attention_mask=allowed, position_ids=positions, inputs_embeds=[None, suffix], past_key_values=cache,
            use_cache=True, fill_kv_cache=False,
        )
        return flow.action_out_proj(embeddings[1].float())


def prefix_geometry(padding, marker):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    return make_att_2d_masks(padding, marker), padding.int().cumsum(dim=1, dtype=torch.int32) - 1


def expert_geometry(padding, length):
    index = torch.arange(length, device=padding.device, dtype=torch.int32)
    left = padding[:, None, :].expand(-1, length, -1)
    causal = (index[None, :] <= index[:, None])[None, :, :].expand(padding.shape[0], -1, -1)
    positions = padding.int().sum(dim=-1, dtype=torch.int32)[:, None] + index[None, :]
    return torch.cat((left, causal), dim=2), positions


def time_embeddings(flow, device):
    from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding

    count = flow.config.num_steps
    times = torch.tensor([1.0 - i / count for i in range(count)], dtype=torch.float32, device=device)
    vectors = create_sinusoidal_pos_embedding(times, flow.vlm_with_expert.expert_hidden_size,
                                              flow.config.min_period, flow.config.max_period, device=device)
    return tuple(vectors.half().split(1))


class Flow:
    """Run a static prefix once and reuse that cache through Euler flow steps."""

    def __init__(self, policy, engines=None):
        self.flow = policy.model
        self.vision, self.prefix, self.expert = Vision(self.flow), Prefix(self.flow), Expert(self.flow)
        self.engines = engines or {}
        self.times = time_embeddings(self.flow, next(policy.parameters()).device)
        self.integrator = self.integrate

    def component(self, name, *args):
        engine = self.engines.get(name)
        return engine(*args) if engine else getattr(self, name)(*args)

    def __call__(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        if kwargs or noise is None:
            raise ValueError("The static TensorRT LIBERO policy requires explicit noise and ordinary flow matching")
        core = self.flow.vlm_with_expert
        lang_tokens, lang_masks = pad_language(lang_tokens, lang_masks)
        vision = self.engines.get("vision")
        if vision:
            native_embed = core.embed_image
            core.embed_image = lambda image: vision(image.half().contiguous())[0]
        try:
            prefix, padding, marker = self.flow.embed_prefix(images, img_masks, lang_tokens, lang_masks, state)
        finally:
            if vision:
                core.embed_image = native_embed
        allowed, positions = prefix_geometry(padding, marker)
        cache = self.component("prefix", prefix, allowed, positions)
        allowed, positions = expert_geometry(padding, noise.shape[1])
        return self.integrator(noise, allowed, positions, *cache)

    def integrate(self, noise, allowed, positions, *cache):
        dt = -1.0 / len(self.times)
        for time in self.times:
            velocity = self.component("expert", noise, time, allowed, positions, *cache)
            if isinstance(velocity, tuple):
                velocity, = velocity
            noise = noise + dt * velocity
        return noise

    def release(self):
        # Graph replay refers to buffers and TensorRT contexts owned by this flow.
        if isinstance(self.integrator, CapturedCall) and self.integrator.graph is not None:
            self.integrator.graph.reset()
        self.integrator = None
        for engine in self.engines.values():
            engine.context = None
            engine.engine = None
            engine.runtime = None
            engine.logger = None
        self.engines.clear()


class Engine:
    """Bind one static engine to Torch's current stream and allocate outputs in Torch."""

    def __init__(self, path, inputs, outputs, expected_sha):
        trt = tensorrt()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != expected_sha:
            raise ValueError(f"Engine digest mismatch for {path.name}")
        self.engine = self.runtime.deserialize_cuda_engine(payload)
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not deserialize {path.name}")
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs = inputs, outputs
        self.dtypes = {trt.float16: torch.float16, trt.float32: torch.float32, trt.bool: torch.bool,
                       trt.int32: torch.int32, trt.int64: torch.int64}
        bindings = {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
        if set(inputs) | set(outputs) != bindings:
            raise ValueError(f"Unexpected bindings for {path.name}: {sorted(bindings)}")

    def __call__(self, *args):
        if len(args) != len(self.inputs):
            raise ValueError("TensorRT input count changed")
        device = args[0].device
        inputs = []
        for name, tensor in zip(self.inputs, args, strict=True):
            shape = tuple(self.engine.get_tensor_shape(name))
            if tuple(tensor.shape) != shape or tensor.device != device or tensor.device.type != "cuda":
                raise ValueError(f"TensorRT profile for {name} requires CUDA tensor {shape}")
            inputs.append(tensor.to(dtype=self.dtypes[self.engine.get_tensor_dtype(name)]).contiguous())
        outputs = tuple(torch.empty(tuple(self.engine.get_tensor_shape(name)), device=device,
                                    dtype=self.dtypes[self.engine.get_tensor_dtype(name)]) for name in self.outputs)
        for name, tensor in zip((*self.inputs, *self.outputs), (*inputs, *outputs), strict=True):
            if not self.context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError(f"TensorRT could not bind {name}")
        if not self.context.execute_async_v3(torch.cuda.current_stream(device).cuda_stream):
            raise RuntimeError("TensorRT enqueue failed")
        return outputs


class CapturedCall:
    """Capture a static tensor call and copy new inputs before each replay."""

    def __init__(self, function):
        self.function = function
        self.graph = None

    def __call__(self, *incoming):
        if self.graph is None:
            self.static = tuple(value.clone() for value in incoming)
            current = torch.cuda.current_stream()
            warm = torch.cuda.Stream()
            warm.wait_stream(current)
            with torch.cuda.stream(warm):
                for _ in range(2):
                    self.function(*self.static)
            current.wait_stream(warm)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=warm):
                self.result = self.function(*self.static)
            self.graph = graph
        for target, value in zip(self.static, incoming, strict=True):
            if target.shape != value.shape or target.dtype != value.dtype:
                raise ValueError("CUDA Graph input shape or dtype changed")
            target.copy_(value)
        self.graph.replay()
        return self.result


class CapturedFlow:
    """Try a full flow capture, including the image and prefix path."""

    def __init__(self, flow):
        self.flow = flow
        self.capture = None

    def __call__(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        if kwargs or noise is None:
            raise ValueError("CUDA Graph replay requires explicit noise")
        tokens, masks = pad_language(lang_tokens, lang_masks)
        if self.capture is None:
            count = len(images)

            def evaluate(*inputs):
                return self.flow(inputs[:count], inputs[count:2 * count], *inputs[2 * count:-1], noise=inputs[-1])

            self.capture = CapturedCall(evaluate)
        return self.capture(*images, *img_masks, tokens, masks, state, noise)


def install(backend, manifest_path: Path, *, graph_expert: bool = False):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["weights_sha256"] != WEIGHTS_SHA or not manifest["components"]:
        raise ValueError("The engines must be built from the verified LIBERO checkpoint")
    engines = {name: Engine(manifest_path.parent / spec["file"], spec["inputs"], spec["outputs"], spec["engine_sha256"])
               for name, spec in manifest["components"].items()}
    flow = Flow(backend.policy, engines)
    runtime = manifest["runtime"]
    if graph_expert:
        if "expert" not in engines:
            raise ValueError("Expert CUDA Graph capture requires a TensorRT expert engine")
        flow.integrator = CapturedCall(flow.integrate)
        runtime += "-graph-expert"
    backend.policy.model.sample_actions = flow
    backend.metadata.update(runtime=runtime, trt_components=list(engines),
                            requested_precision=manifest["runtime"])
    return engines
