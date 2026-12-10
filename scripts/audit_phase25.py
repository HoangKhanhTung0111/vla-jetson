"""Check the Phase 2.5 dataset joins, features and actual processor transforms."""

import argparse
import json
from pathlib import Path

from vla_jetson.smolvla_assets import REFINEMENT_EPISODES, dataset_files
from vla_jetson.smolvla_benchmark import processor_stats
from vla_jetson.smolvla_dataset import verify_reference


def audit(assets: Path, reference: dict, benchmark: dict) -> dict:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # Registers the config and processors.
    import pyarrow.parquet as parquet
    import torch

    dataset, model = assets / "dataset", assets / "model"
    verify_reference(dataset, reference, REFINEMENT_EPISODES)
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    config = PreTrainedConfig.from_pretrained(model)
    config.device = "cpu"
    if config.type != SmolVLAPolicy.name or list(config.output_features["action"].shape) != [6]:
        raise ValueError("Expected the pinned six-action SmolVLA architecture")
    keys = ("observation.state", "action")
    episodes = {}
    for episode in REFINEMENT_EPISODES:
        path, _ = dataset_files(episode)
        episodes[episode] = parquet.read_table(dataset / path, columns=["frame_index", *keys]).to_pylist()
    for trial in benchmark["trials"]:
        rows = episodes[trial["episode"]]
        start = trial["frame"]
        window = rows[start:start + config.chunk_size]
        if [row["frame_index"] for row in window] != list(range(start, start + config.chunk_size)):
            raise ValueError("The target window has a discontinuous frame index")
        if trial["state"] != window[0]["observation.state"] or trial["target"] != [row["action"] for row in window]:
            raise ValueError("Stored targets do not match direct parquet reads")

    ranges = {}
    names = info["features"]["action"]["names"]
    for key in keys:
        axes = zip(*(row[key] for episode in episodes.values() for row in episode), strict=True)
        ranges[key] = {}
        for joint, values in zip(names, axes, strict=True):
            ticks = [value / (360 / 4096) for value in values]
            ranges[key][joint] = {"min": min(values), "max": max(values),
                                  "max_residual_from_legacy_angle_grid_ticks": max(abs(t - round(t)) for t in ticks)}

    saved_input = processor_stats(model / "policy_preprocessor_step_5_normalizer_processor.safetensors")
    saved_output = processor_stats(model / "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
    state = torch.tensor(benchmark["trials"][0]["state"])
    action = torch.linspace(-1, 1, 6).reshape(1, 1, 6)
    transforms = {}
    for mode, stats_in, stats_out in (("checkpoint", saved_input, saved_output),
                                       ("reference", reference["stats"], reference["stats"])):
        pre, post = make_pre_post_processors(
            config, pretrained_path=str(model),
            preprocessor_overrides={
                "tokenizer_processor": {"tokenizer_name": str(assets / "backbone")},
                "device_processor": {"device": "cpu"},
                "normalizer_processor": {"stats": stats_in},
            },
            postprocessor_overrides={"unnormalizer_processor": {"stats": stats_out}},
        )
        state_out = pre({"task": "Pick up the cube and place it in the box.", "observation.state": state})[keys[0]][0]
        action_out = post(action)
        if mode == "checkpoint":
            torch.testing.assert_close(state_out, state, atol=0, rtol=0)
            torch.testing.assert_close(action_out, action, atol=0, rtol=0)
        else:
            state_mean, state_std = (torch.tensor(stats_in[keys[0]][key]) for key in ("mean", "std"))
            action_mean, action_std = (torch.tensor(stats_out[keys[1]][key]) for key in ("mean", "std"))
            torch.testing.assert_close(state_out, (state - state_mean) / (state_std + 1e-8))
            torch.testing.assert_close(action_out, action * action_std + action_mean)
        transforms[mode] = {"state_out": state_out.tolist(), "action_out": action_out.tolist()}

    return {
        "robot_type": info["robot_type"], "fps": info["fps"], "joint_order": names, "ranges": ranges,
        "chunk_size": config.chunk_size, "alignment_verified_windows": len(benchmark["trials"]),
        "reference_episodes": reference["episodes"], "reference_rows": reference["rows"],
        "saved_state_features": sorted(saved_input), "saved_action_features": sorted(saved_output),
        "checkpoint_action_statistics": saved_output,
        "pi_aloha_adapter": config.adapt_to_pi_aloha, "pi_aloha_delta_actions": config.use_delta_joint_actions_aloha,
        "processor_check": {"state_input": state.tolist(), "action_input": action.tolist(), "transforms": transforms},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.assets.resolve(), json.loads(args.reference.read_text(encoding="utf-8")),
                   json.loads(args.benchmark.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
