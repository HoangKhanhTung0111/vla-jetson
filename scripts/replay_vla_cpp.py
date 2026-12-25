"""Compare a vla.cpp SmolVLA build with the saved Phase 6 action chunks."""

import argparse
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import os
from time import perf_counter_ns

from vla_jetson.benchmark_metrics import action_error
from vla_jetson.libero_wire import Observation, SIZE


FloatPointer = C.POINTER(C.c_float)
IntPointer = C.POINTER(C.c_int32)


class Image(C.Structure):
    _fields_ = [("data", C.c_void_p), ("width", C.c_int32), ("height", C.c_int32), ("format", C.c_int32)]


class Inputs(C.Structure):
    _fields_ = [
        ("images", C.POINTER(Image)), ("n_images", C.c_int32),
        ("precomputed_img_emb", FloatPointer), ("n_img_views", C.c_int32),
        ("lang_tokens", IntPointer), ("n_lang", C.c_int32),
        ("state", FloatPointer), ("noise", FloatPointer),
        ("attention_mask", IntPointer), ("attention_mask_n", C.c_int32),
        ("timing_detail", C.c_int32),
    ]


def predict(lib, model, obs, tokenize, timings=None, *, image_size=512, token_ids=None):
    import torch

    began = perf_counter_ns()
    pixels = []
    for image in obs.images:
        rgb = torch.frombuffer(bytearray(image), dtype=torch.uint8).reshape(SIZE, SIZE, 3)
        chw = rgb.permute(2, 0, 1).contiguous().float().div_(255).unsqueeze(0)
        resized = torch.nn.functional.interpolate(chw, size=(image_size, image_size), mode="bilinear", align_corners=False)
        pixels.append(resized[0].permute(1, 2, 0).contiguous())
    # ABI v1 float RGB format is interleaved and expects values in [0, 1].
    images = (Image * 2)(*(Image(rgb.data_ptr(), image_size, image_size, 1) for rgb in pixels))
    if token_ids is None:
        token_ids = tokenize(obs.task if obs.task.endswith("\n") else obs.task + "\n",
                             truncation=True, max_length=48)["input_ids"]
    tokens = (C.c_int32 * len(token_ids))(*token_ids)
    state = (C.c_float * 32)(*obs.state)
    noise = (C.c_float * 1600).from_buffer_copy(obs.noise)
    inputs = Inputs(images=images, n_images=len(images), lang_tokens=tokens,
                    n_lang=len(tokens), state=state, noise=noise)
    output, size = FloatPointer(), C.c_int64()
    prepared = perf_counter_ns()
    status = lib.vla_predict(model, C.byref(inputs), C.byref(output), C.byref(size))
    if timings is not None:
        timings.update(prepare_ms=(prepared - began) / 1e6,
                       inference_ms=(perf_counter_ns() - prepared) / 1e6)
    try:
        if status != 0 or size.value != 1600:
            raise RuntimeError(f"vla_predict returned status={status}, size={size.value}")
        return [output[i:i + 7] for i in range(0, size.value, 32)], token_ids
    finally:
        if output:
            lib.vla_free_actions(output)


def load_model(library, gguf):
    os.environ["VLA_NUM_STEPS"] = "10"
    lib = C.CDLL(str(library.resolve()))
    if lib.vla_abi_version() != 1:
        raise RuntimeError("Expected vla.cpp ABI 1")
    lib.vla_model_load.argtypes = [C.c_char_p] * 3
    lib.vla_model_load.restype = C.c_void_p
    lib.vla_model_free.argtypes = [C.c_void_p]
    lib.vla_model_free.restype = None
    lib.vla_predict.argtypes = [C.c_void_p, C.POINTER(Inputs), C.POINTER(FloatPointer), C.POINTER(C.c_int64)]
    lib.vla_predict.restype = C.c_int32
    lib.vla_free_actions.argtypes = [FloatPointer]
    lib.vla_free_actions.restype = None
    model = lib.vla_model_load(None, os.fsencode(gguf), None)
    if not model:
        raise RuntimeError("vla.cpp failed to load the GGUF")
    return lib, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "gguf", "tokenizer", "phase6", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")

    from transformers import AutoTokenizer
    import torch

    torch.set_num_threads(1)
    tokenize = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    references = {}
    for name in ("torch-fp16", "trt-fp16"):
        report = json.loads((args.phase6 / f"bench-{name}/benchmark.json").read_text())
        if report["backend"]["denoising_steps"] != 10 or report["backend"]["revision"] != "6721902bc4d61e50a3bfdb11dfb4cb626f05d102":
            raise ValueError(f"Unexpected {name} checkpoint or solver")
        rows = report["measurements"]
        references[name] = {row["sha256"]: row for row in rows}
        if len(rows) != 12 or len(references[name]) != 12:
            raise ValueError(f"Expected 12 distinct observations from {name}")
    if references["torch-fp16"].keys() != references["trt-fp16"].keys():
        raise ValueError("Reference observation sets differ")
    entries = list(references["torch-fp16"].values())

    lib, model = load_model(args.library, args.gguf)
    results = []
    try:
        for ref in entries[:1] if args.pilot else entries:
            payload = (args.phase6 / "inputs" / ref["path"]).read_bytes()
            digest = sha256(payload).hexdigest()
            obs = Observation.decode(payload)
            noise_digest = sha256(obs.noise).hexdigest()
            if digest != ref["sha256"] or any(noise_digest != rows[digest]["noise_sha256"] for rows in references.values()):
                raise ValueError("Replay observation or noise differs from saved references")
            actions, tokens = predict(lib, model, obs, tokenize)
            metrics = {}
            for name, rows in references.items():
                expected = rows[digest]["actions"]
                metrics[name] = {"chunk": action_error(actions, expected),
                                 "first": action_error(actions[:1], expected[:1])}
            results.append({"sha256": digest, "noise_sha256": noise_digest, "path": ref["path"],
                            "tokens": tokens, "actions": actions, "error": metrics})
    finally:
        lib.vla_model_free(model)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
