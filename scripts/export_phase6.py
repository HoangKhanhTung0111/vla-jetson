"""Export the separate LIBERO vision, cache-fill and single-denoising-step graphs."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from vla_jetson.libero_assets import WEIGHTS_SHA
from vla_jetson.libero_policy import FP16Policy
from vla_jetson.libero_trt import Flow, cache_names, expert_geometry, pad_language, prefix_geometry
from vla_jetson.libero_wire import Observation


COMPONENTS = ("vision", "prefix", "expert")


@contextmanager
def fixed_vision_positions(module, example):
    """Specialize the pinned all-valid image geometry with the upstream position IDs."""
    embedding = module.flow.vlm_with_expert.get_vlm_model().vision_model.embeddings
    positions = []
    with embedding.position_embedding.register_forward_pre_hook(lambda _, args: positions.append(args[0].clone())):
        expected = module(example)
    ids, = positions

    def fixed(pixel_values, patch_attention_mask):
        patches = embedding.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        return patches + embedding.position_embedding(ids)

    with patch.object(embedding, "forward", fixed):
        torch.testing.assert_close(module(example), expected, rtol=0, atol=0)
        yield


def inputs_for(backend, observation):
    batch, noise = backend.prepare(observation)
    policy = backend.policy
    images, image_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    tokens, masks = pad_language(batch["observation.language.tokens"], batch["observation.language.attention_mask"])
    flow = Flow(policy)
    embeddings, padding, marker = flow.flow.embed_prefix(images, image_masks, tokens, masks, state)
    allowed, positions = prefix_geometry(padding, marker)
    prefix = (embeddings, allowed, positions)
    kv = flow.prefix(*prefix)
    allowed, positions = expert_geometry(padding, noise.shape[1])
    return flow, {"vision": (images[0].half(),), "prefix": prefix, "expert": (noise, flow.times[0], allowed, positions, *kv)}


def read_inputs(folder, split):
    entries = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
    cases = {name: {(e["suite"], e["task"], e["init"]) for e in entries if e["split"] == name}
             for name in ("calibration", "validation")}
    if (not all(cases.values()) or cases["calibration"] & cases["validation"]
            or any(task == 0 and suite in ("libero_spatial", "libero_object")
                   for suite, task, _ in cases["calibration"] | cases["validation"])):
        raise ValueError("Calibration, validation and the fixed evaluation tasks must be disjoint")
    seen = set()
    for entry in entries:
        payload = (folder / entry["path"]).read_bytes()
        actual = sha256(payload).hexdigest()
        if actual != entry["sha256"] or actual in seen:
            raise ValueError("Input digest mismatch or duplicated observation")
        seen.add(actual)
        observation = Observation.decode(payload)
        if observation.step != entry["step"]:
            raise ValueError("Observation step does not match the case manifest")
        if entry["split"] == split:
            yield entry, observation


def calibrate(backend, folder):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    maxima = {}
    flow = Flow(backend.policy)
    samples = []
    with ExitStack() as stack:
        for name, module in flow.flow.named_modules():
            if not isinstance(module, nn.Linear) or module.in_features < 64:
                continue

            def observe(_module, args, key=name):
                maximum = args[0].abs().amax()
                maxima[key] = torch.maximum(maxima[key], maximum) if key in maxima else maximum

            stack.callback(module.register_forward_pre_hook(observe).remove)
        for entry, observation in read_inputs(folder, "calibration"):
            batch, noise = backend.prepare(observation)
            images, masks = backend.policy.prepare_images(batch)
            state = backend.policy.prepare_state(batch)
            flow(images, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], state, noise=noise)
            samples.append(entry)
    return {"weights_sha256": WEIGHTS_SHA, "samples": samples,
            "activation_absmax": {name: float(value) for name, value in maxima.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
    parser.add_argument("--observation", type=Path)
    parser.add_argument("--inputs", type=Path, help="Recorded split folders for activation calibration")
    parser.add_argument("--components", choices=COMPONENTS, nargs="+", default=COMPONENTS)
    args = parser.parse_args()
    if (args.observation is None) == (args.inputs is None):
        parser.error("Use one observation to export graphs, or --inputs to calibrate")
    args.output.mkdir(parents=True, exist_ok=True)
    backend = FP16Policy(args.assets)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        if args.inputs:
            calibration = calibrate(backend, args.inputs)
            (args.output / "calibration.json").write_text(json.dumps(calibration, allow_nan=False, indent=2) + "\n",
                                                          encoding="utf-8")
            return
        observation = Observation.decode(args.observation.read_bytes())
        flow, values = inputs_for(backend, observation)
        names = cache_names(flow.flow)
        bindings = {"vision": (("pixels",), ("image_embedding",)),
                    "prefix": (("embeddings", "allowed", "positions"), names),
                    "expert": (("latent", "time_embedding", "allowed", "positions", *names), ("velocity",))}
        for name in args.components:
            inputs, outputs = bindings[name]
            module = getattr(flow, name)
            path = args.output / f"{name}.onnx"
            print(f"Exporting {name}: {[tuple(value.shape) for value in values[name]]}", flush=True)
            specialization = fixed_vision_positions(module, values[name][0]) if name == "vision" else nullcontext()
            with specialization:
                torch.onnx.export(module, values[name], str(path), opset_version=19, input_names=list(inputs),
                                  output_names=list(outputs), do_constant_folding=False, dynamo=False)
            spec = {"inputs": inputs, "outputs": outputs, "input_shapes": [tuple(x.shape) for x in values[name]],
                    "checkpoint": WEIGHTS_SHA, "opset": 19}
            (args.output / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
