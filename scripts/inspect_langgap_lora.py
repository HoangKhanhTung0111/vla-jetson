"""Inspect LoRA weight shapes and optional dataset metadata without starting training."""

import argparse
import json
from math import prod
from pathlib import Path
import re

from vla_jetson.libero_assets import verify_model
from vla_jetson.libero_wire import ACTION_DIM, CAMERAS, SIZE, STATE_DIM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
    parser.add_argument("--config", type=Path, default=Path("configs/langgap_lora_pilot.json"))
    parser.add_argument("--dataset-info", type=Path, help="Optional pinned LeRobot meta/info.json")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    peft = settings["peft"]
    if peft["method_type"] != "LORA" or peft["full_training_modules"] or type(peft["r"]) is not int or peft["r"] < 1:
        parser.error("Expected adapter-only LoRA and a positive rank")
    verify_model(args.assets)
    with (args.assets / "model" / "model.safetensors").open("rb") as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
    tensors = {name: entry["shape"] for name, entry in header.items() if name != "__metadata__"}
    matcher = re.compile(peft["target_modules"])
    targets = [shape for name, shape in tensors.items()
               if name.endswith(".weight") and matcher.fullmatch(name.removesuffix(".weight"))]
    if not targets or any(len(shape) != 2 for shape in targets):
        parser.error("LoRA target pattern must match linear weight matrices in the pinned checkpoint")
    count = sum(prod(shape) for shape in tensors.values())
    trainable = sum(peft["r"] * sum(shape) for shape in targets)
    result = {"checkpoint_parameters": count, "target_linear_layers": len(targets), "adapter_parameters": trainable,
              "adapter_fp32_bytes": trainable * 4, "weights_only_16bit_lower_bound_bytes": count * 2}
    if args.dataset_info:
        info = json.loads(args.dataset_info.read_text(encoding="utf-8"))
        features = info["features"]
        shapes = {name: ("video", [SIZE, SIZE, 3]) for name in CAMERAS}
        shapes |= {"observation.state": ("float32", [STATE_DIM]), "action": ("float32", [ACTION_DIM])}
        if any((features[key]["dtype"], features[key]["shape"]) != value for key, value in shapes.items()):
            parser.error("Dataset feature dtypes or shapes differ from the LIBERO policy contract")
        result["dataset_metadata"] = {key: info[key] for key in ("robot_type", "fps", "total_episodes", "total_frames", "total_tasks")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
