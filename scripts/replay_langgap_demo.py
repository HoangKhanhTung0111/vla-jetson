"""Download minimal YC11Hou/langgap_full metadata & demos and replay in LIBERO Scene 2."""

import argparse
import json
from pathlib import Path

import av
from huggingface_hub import hf_hub_download, list_repo_files
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from vla_jetson.libero_rollout import adapt_observation, make_env
from vla_jetson.libero_wire import CAMERAS, SIZE


REPO_ID = "YC11Hou/langgap_full"
REVISION = "5283f87d62450ab9a2479241845cd41ab698958d"
TARGET_TASKS = {
    26: ("salad_dressing_1", "pick up the salad dressing and place it in the basket"),
    54: ("tomato_sauce_1", "Pick the tomato sauce and place it in the basket"),
    55: ("milk_1", "Pick the milk and place it in the basket"),
}


def fetch(filename: str, out_dir: Path) -> Path:
    path = hf_hub_download(
        repo_id=REPO_ID,
        revision=REVISION,
        filename=filename,
        repo_type="dataset",
        local_dir=str(out_dir),
    )
    return Path(path)


def decode_first_frame(video_path: Path, timestamp_sec: float) -> np.ndarray:
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        if timestamp_sec > 0:
            target = int(timestamp_sec / float(stream.time_base))
            container.seek(target, stream=stream, any_frame=False, backward=True)
        for frame in container.decode(video=0):
            t = float(frame.pts * stream.time_base) if frame.pts is not None else 0.0
            if t + 1e-3 >= timestamp_sec:
                return frame.to_ndarray(format="rgb24")
        raise RuntimeError(f"Could not decode frame at {timestamp_sec}s from {video_path}")


def norm_corr(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float32).ravel()
    fb = b.astype(np.float32).ravel()
    fa = (fa - fa.mean()) / (fa.std() + 1e-8)
    fb = (fb - fb.mean()) / (fb.std() + 1e-8)
    return float((fa * fb).mean())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/langgap/replay-check"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    info_path = fetch("meta/info.json", out)
    tasks_path = fetch("meta/tasks.parquet", out)
    stats_path = fetch("meta/stats.json", out)
    info = json.loads(info_path.read_text(encoding="utf-8"))
    tasks_df = pq.read_table(tasks_path).to_pandas()

    all_files = list_repo_files(REPO_ID, revision=REVISION, repo_type="dataset")
    ep_files = sorted(f for f in all_files if f.startswith("meta/episodes/") and f.endswith(".parquet"))
    ep_frames = []
    for ef in ep_files:
        ep_frames.append(pq.read_table(fetch(ef, out)).to_pandas())
    import pandas as pd
    ep_df = pd.concat(ep_frames, ignore_index=True)

    # Read episode -> task_index directly from the single data parquet shard.
    task_map = {int(row["task_index"]): str(idx) for idx, row in tasks_df.iterrows()}
    shard_rel = "data/chunk-000/file-000.parquet"
    shard_df = pq.read_table(fetch(shard_rel, out)).to_pandas()
    ep_task = shard_df.groupby("episode_index")["task_index"].agg(["min", "max"])
    if not (ep_task["min"] == ep_task["max"]).all():
        raise ValueError("Found episode spanning multiple task_index values")
    ep_task_map = ep_task["min"].astype(int).to_dict()
    ep_df["_tid"] = ep_df["episode_index"].map(ep_task_map)
    if ep_df["_tid"].isna().any():
        raise ValueError("Some episodes in metadata are missing from data parquet")
    ep_df["_tid"] = ep_df["_tid"].astype(int)
    counts = ep_df["_tid"].value_counts().to_dict()
    object_counts = {tid: {"task": task_map[tid], "episodes": int(counts.get(tid, 0))} for tid in list(range(20, 30)) + [52, 53, 54, 55] if tid in task_map}

    # Find 1 episode per target task (26, 54, 55).
    chosen = {}
    for tid, (target_obj, task_str) in TARGET_TASKS.items():
        sub = ep_df[ep_df["_tid"] == tid]
        if len(sub) == 0:
            raise RuntimeError(f"No episodes found for task {tid}: {task_str}")
        chosen[tid] = sub.iloc[0]

    # Download only the required data shards & one video file for orientation check.
    results = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "fps": info.get("fps"),
        "robot_type": info.get("robot_type"),
        "total_episodes": info.get("total_episodes"),
        "features": {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in info["features"].items() if k in (*CAMERAS, "observation.state", "action")},
        "object_task_counts": object_counts,
        "camera_check": None,
        "replays": [],
    }

    # Load all init states for Scene 2 once.
    env, contract = make_env("libero_object", task_id=2, init_state=0)
    try:
        native = env._env.env
        relation, goal, destination = native.parsed_problem["goal_state"][0]
        init_eef = {}
        init_obs_img = {}
        for st in range(contract["init_state_count"]):
            env.init_state_id = st
            raw, _ = env.reset(seed=42 + st)
            obs0 = adapt_observation(raw, env.task_description, 42 + st, 0)
            init_eef[st] = np.asarray(obs0.state, dtype=np.float32)
            init_obs_img[st] = np.frombuffer(obs0.images[0], dtype=np.uint8).reshape(SIZE, SIZE, 3)

        for tid, ep_row in chosen.items():
            target_obj, task_str = TARGET_TASKS[tid]
            ep_idx = int(ep_row["episode_index"])
            frames = shard_df[shard_df["episode_index"] == ep_idx].sort_values("frame_index")
            states = np.stack([np.asarray(x, dtype=np.float32) for x in frames["observation.state"].to_numpy()])
            actions = np.stack([np.asarray(x, dtype=np.float32) for x in frames["action"].to_numpy()])

            # Match closest init_state in Scene 2 by EEF pos + gripper.
            best_st = min(init_eef, key=lambda st: float(np.linalg.norm(init_eef[st][:3] - states[0, :3])))
            init_dist = float(np.linalg.norm(init_eef[best_st][:3] - states[0, :3]))

            # Camera orientation check on the first target episode (stock task 26).
            if results["camera_check"] is None:
                v_chunk = int(ep_row["videos/observation.images.image/chunk_index"])
                v_file = int(ep_row["videos/observation.images.image/file_index"])
                v_ts = float(ep_row["videos/observation.images.image/from_timestamp"])
                vid_rel = f"videos/observation.images.image/chunk-{v_chunk:03d}/file-{v_file:03d}.mp4"
                vid_path = fetch(vid_rel, out)
                demo_img = decode_first_frame(vid_path, v_ts)
                lib_flipped = init_obs_img[best_st]
                lib_upright = lib_flipped[::-1, ::-1]
                corr_flipped = norm_corr(demo_img, lib_flipped)
                corr_upright = norm_corr(demo_img, lib_upright)
                panel = np.concatenate([demo_img, lib_flipped, lib_upright], axis=1)
                Image.fromarray(panel).save(out / "camera-check.png")
                results["camera_check"] = {
                    "video_file": vid_rel,
                    "episode_index": ep_idx,
                    "matched_init_state": int(best_st),
                    "corr_vs_libero_flipped": corr_flipped,
                    "corr_vs_libero_upright": corr_upright,
                    "demo_shape": list(demo_img.shape),
                    "panel_path": str(out / "camera-check.png"),
                }

            # Replay action sequence at 1x (1 sim step/action) and 2x (2 sim steps/action for 10Hz -> 20Hz).
            for repeat_factor in (1, 2):
                env.init_state_id = int(best_st)
                raw, _ = env.reset(seed=42 + int(best_st))
                success = False
                canonical_success = False
                steps_run = 0
                for act in actions:
                    for _ in range(repeat_factor):
                        raw, _, done, _ = env._env.step(act)
                        steps_run += 1
                        canonical_success = bool(env._env.check_success())
                        success = bool(native._eval_predicate([relation, target_obj, destination]))
                        if success:
                            break
                    if success:
                        break
                obs_end = adapt_observation(env._format_raw_obs(raw), task_str, 42 + int(best_st), steps_run)
                inside = [obj for obj in native.objects_dict if obj != "basket_1" and native._eval_predicate([relation, obj, destination])]
                end_dist = float(np.linalg.norm(np.asarray(obs_end.state[:3]) - states[-1, :3]))
                results["replays"].append({
                    "task_index": tid,
                    "task": task_str,
                    "target": target_obj,
                    "episode_index": ep_idx,
                    "demo_frames": int(len(actions)),
                    "matched_init_state": int(best_st),
                    "init_eef_l2_m": round(init_dist, 5),
                    "repeat_factor": repeat_factor,
                    "sim_steps": steps_run,
                    "target_success": success,
                    "canonical_success": canonical_success,
                    "inside": inside,
                    "end_eef_l2_m": round(end_dist, 5),
                    "action_min": [round(float(x), 4) for x in actions.min(axis=0)],
                    "action_max": [round(float(x), 4) for x in actions.max(axis=0)],
                    "gripper_start_end": [round(float(actions[0, 6]), 3), round(float(actions[-1, 6]), 3)],
                })
    finally:
        env.close()

    (out / "replay-summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
