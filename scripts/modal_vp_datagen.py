"""Parallel 10-worker Modal CPU data generation & packing for Visual-Prompted SmolVLA (1,200 eps)."""

import json
from pathlib import Path

import modal


VOLUME_NAME = "vla-jetson-langgap"
FORBIDDEN_STATES = (0, 2, 4, 5)
TRAIN_STATES = tuple(s for s in range(6, 50) if s not in FORBIDDEN_STATES)

datagen_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "ffmpeg",
        "git",
        "libgl1",
        "libegl1",
        "libegl-mesa0",
        "libgl1-mesa-dri",
        "libgles2",
        "libosmesa6",
        "libglib2.0-0",
        "libglfw3",
    )
    .pip_install(
        "torch==2.7.1",
        "torchvision==0.22.1",
        "lerobot[smolvla,libero]==0.4.4",
        "opencv-python-headless",
        "pyarrow",
        "av",
        "huggingface_hub",
        "safetensors",
        "num2words",
        "scipy",
    )
    .env(
        {
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "PYTHONPATH": "/root/repo",
        }
    )
    .run_commands(
        "python -c \""
        "import os, shutil; from pathlib import Path; "
        "from lerobot.envs.libero import _get_suite; "
        "from libero.libero import get_libero_path; "
        "_get_suite('libero_object'); "
        "src = Path('/root/.cache/libero/assets'); "
        "dst = Path(get_libero_path('assets')); "
        "print('LIBERO_ASSETS_CHECK', src.exists(), dst, flush=True); "
        "(src.exists() and dst.resolve() != src.resolve()) and (shutil.rmtree(dst, ignore_errors=True), dst.parent.mkdir(parents=True, exist_ok=True), os.symlink(src, dst))"
        "\""
    )
    .add_local_dir("scripts", remote_path="/root/repo/scripts")
    .add_local_dir("vla_jetson", remote_path="/root/repo/vla_jetson")
)

app = modal.App("vla-jetson-vp-datagen")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _patch_frozen_stats_plus(dataset_root: Path, model_dir: Path) -> dict:
    """Copy frozen normalizer stats from smolvla_libero_plus into dataset meta/stats.json."""
    import numpy as np
    from safetensors import safe_open

    stats_path = dataset_root / "meta" / "stats.json"
    backup_path = dataset_root / "meta" / "stats_upstream.json"
    if not backup_path.exists():
        backup_path.write_text(stats_path.read_text(encoding="utf-8"), encoding="utf-8")
    stats = json.loads(backup_path.read_text(encoding="utf-8"))

    pre_file = model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"
    post_file = model_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"

    frozen = {}
    with safe_open(str(pre_file), framework="numpy") as f:
        for k in ("observation.state.mean", "observation.state.std", "action.mean", "action.std"):
            frozen[k] = f.get_tensor(k).astype("float64").tolist()

    if post_file.exists():
        with safe_open(str(post_file), framework="numpy") as f:
            for k in ("action.mean", "action.std"):
                if k in f.keys():
                    post_vals = f.get_tensor(k).astype("float64")
                    diff = float(np.abs(post_vals - np.asarray(frozen[k], dtype="float64")).max())
                    if diff > 1e-6:
                        raise RuntimeError(f"Mismatch between pre/post {k}: max_diff={diff}")

    stats["observation.state"]["mean"] = frozen["observation.state.mean"]
    stats["observation.state"]["std"] = frozen["observation.state.std"]
    stats["action"]["mean"] = frozen["action.mean"]
    stats["action"]["std"] = frozen["action.std"]
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return frozen


@app.function(image=datagen_image, volumes={"/vol": vol}, cpu=2, memory=4096, timeout=3600)
def generate_task_shard(
    task_id: int,
    per_shard: int = 30,
    out_subdir: str = "vp_shards_1200",
    jitter_px: float = 2.0,
    descend_max_norm: float = 0.45,
    close_steps: int = 15,
    hover_xy_jitter: float = 0.006,
    shard_idx: int = 0,
    n_shards: int = 4,
    wrist_marker: bool = False,
    recovery_prob: float = 0.0,
    max_steps: int = 230,
) -> dict:
    from collections import Counter
    import pickle
    import shutil
    from time import perf_counter
    import numpy as np
    from scripts.vp_generate_data import run_scripted_episode
    from vla_jetson.libero_rollout import make_env

    assert not (set(FORBIDDEN_STATES) & set(TRAIN_STATES)), "Forbidden test state leaked into TRAIN_STATES!"

    shard_dir = Path(f"/vol/{out_subdir}/t{task_id:02d}_s{shard_idx:02d}")
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(10000 + task_id * 137 + shard_idx * 31 + per_shard)
    t0 = perf_counter()

    retry_offsets = [
        ((0.0, 0.0), 0.0),
        ((0.0, 0.0), -0.008),
        ((0.005, 0.0), -0.005),
        ((-0.005, 0.0), -0.005),
        ((0.0, 0.005), 0.004),
        ((0.0, -0.005), -0.010),
    ]

    env, _ = make_env("libero_object", task_id=task_id, init_state=TRAIN_STATES[0])
    try:
        env.reset(seed=42)
        native = env._env.env
        objects = sorted(k for k in native.objects_dict.keys() if k != "basket_1")
        per_sku: Counter[str] = Counter()
        snaps_by_sku: dict[str, dict] = {}
        saved = 0
        swap_saved = 0
        attempts = 0
        idx = 0

        while saved < per_shard:
            global_idx = shard_idx * per_shard + idx
            target_obj = objects[global_idx % len(objects)]
            state = int(TRAIN_STATES[(global_idx * 7 + task_id * 3) % len(TRAIN_STATES)])
            idx += 1

            # Guard against infinite loops if one object refuses to succeed.
            if attempts > per_shard * 4:
                raise RuntimeError(
                    f"Task {task_id} shard {shard_idx}: exceeded max attempts ({attempts}) at saved={saved}/{per_shard}"
                )

            ep_ok = None
            for r_i, (xy_off, z_off) in enumerate(retry_offsets):
                env.init_state_id = state
                ep_seed = 2000 + task_id * 10000 + global_idx * 10 + r_i
                attempts += 1
                res = run_scripted_episode(
                    env,
                    target_obj,
                    ep_seed,
                    rng,
                    renderer=None,
                    scene_opt=None,
                    jitter_px=jitter_px,
                    xy_offset=xy_off,
                    z_offset=z_off,
                    max_steps=max_steps,
                    record_frames=True,
                    descend_max_norm=descend_max_norm,
                    close_steps=close_steps,
                    hover_xy_jitter=hover_xy_jitter,
                    wrist_marker=wrist_marker,
                    recovery_prob=recovery_prob,
                )
                if res["success"]:
                    ep_ok = res
                    break

            if ep_ok is None:
                continue

            cam1 = np.stack([f[0] for f in ep_ok["frames"]], axis=0).astype(np.uint8)
            cam2 = np.stack([f[1] for f in ep_ok["frames"]], axis=0).astype(np.uint8)
            state_arr = np.stack(ep_ok["states"], axis=0).astype(np.float32)
            action_arr = np.stack(ep_ok["actions"], axis=0).astype(np.float32)
            meta = {
                "task_id": task_id,
                "shard_idx": shard_idx,
                "state": state,
                "target_obj": ep_ok["target_obj"],
                "sku": ep_ok["sku"],
                "canonical_goal": ep_ok["canonical_goal"],
                "is_swap": bool(ep_ok["is_swap"]),
                "steps": int(ep_ok["steps"]),
                "u0_wire": ep_ok["u0_wire"],
                "v0_wire": ep_ok["v0_wire"],
                "u0_clean": ep_ok["u0_clean"],
                "v0_clean": ep_ok["v0_clean"],
                "jitter_px": jitter_px,
                "descend_max_norm": descend_max_norm,
                "close_steps": close_steps,
                "hover_xy_jitter": hover_xy_jitter,
                "wrist_marker": bool(wrist_marker),
                "used_recovery": bool(ep_ok.get("used_recovery", False)),
            }
            np.savez(
                str(shard_dir / f"ep_{saved:04d}.npz"),
                cam1=cam1,
                cam2=cam2,
                state=state_arr,
                action=action_arr,
                meta_json=json.dumps(meta),
            )
            if ep_ok["sku"] not in snaps_by_sku:
                snaps_by_sku[ep_ok["sku"]] = {
                    "success": True,
                    "snaps": ep_ok["snaps"],
                }
            per_sku[ep_ok["sku"]] += 1
            saved += 1
            if ep_ok["is_swap"]:
                swap_saved += 1
            if saved % 10 == 0 or saved == per_shard:
                print(
                    f"[t{task_id:02d}_s{shard_idx:02d}] saved={saved}/{per_shard} attempts={attempts} "
                    f"swap={swap_saved} elapsed={perf_counter() - t0:.1f}s",
                    flush=True,
                )
    finally:
        env.close()

    with (shard_dir / "snaps.pkl").open("wb") as f:
        pickle.dump(snaps_by_sku, f)

    summary = {
        "task_id": task_id,
        "shard_idx": shard_idx,
        "n_shards": n_shards,
        "train_states_pool": list(TRAIN_STATES),
        "forbidden_states": list(FORBIDDEN_STATES),
        "saved": saved,
        "swap_saved": swap_saved,
        "attempts": attempts,
        "raw_success_rate_pct": round(100.0 * saved / max(attempts, 1), 1),
        "seconds": round(perf_counter() - t0, 1),
        "per_sku": dict(sorted(per_sku.items())),
        "params": {
            "jitter_px": jitter_px,
            "descend_max_norm": descend_max_norm,
            "close_steps": close_steps,
            "hover_xy_jitter": hover_xy_jitter,
            "wrist_marker": bool(wrist_marker),
            "recovery_prob": recovery_prob,
            "max_steps": max_steps,
        },
    }
    (shard_dir / "shard_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(f"SHARD_DONE t{task_id:02d}_s{shard_idx:02d}: {json.dumps(summary)}", flush=True)
    return summary


@app.function(image=datagen_image, volumes={"/vol": vol}, cpu=16, memory=32768, timeout=10800)
def pack_vp_dataset(shards_subdir: str = "vp_shards_1200", dataset_name: str = "vp_vla_1200") -> dict:
    from collections import Counter
    import pickle
    import shutil
    from time import perf_counter
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from scripts.vp_generate_data import make_sanity_grid
    from scripts.vp_visual_prompt import FIXED_VP_PROMPT
    from vla_jetson.libero_wire import SIZE

    vol.reload()
    shards_root = Path(f"/vol/{shards_subdir}")
    shard_summaries = sorted(shards_root.glob("t*/shard_summary.json"))
    ep_files = sorted(shards_root.glob("t*/ep_*.npz"))
    if not ep_files:
        raise FileNotFoundError(f"No .npz episode files found under {shards_root}")

    total_attempts = 0
    total_swap = 0
    per_task = {}
    per_sku: Counter[str] = Counter()
    snaps_by_sku: dict[str, dict] = {}
    for sp in shard_summaries:
        sd = json.loads(sp.read_text(encoding="utf-8"))
        total_attempts += int(sd["attempts"])
        total_swap += int(sd["swap_saved"])
        tkey = str(sd["task_id"])
        per_task[tkey] = per_task.get(tkey, 0) + int(sd["saved"])
        for sku, cnt in sd["per_sku"].items():
            per_sku[sku] += int(cnt)
        pkl = sp.parent / "snaps.pkl"
        if pkl.exists():
            with pkl.open("rb") as f:
                sdict = pickle.load(f)
            for sku, entry in sdict.items():
                snaps_by_sku.setdefault(sku, entry)

    tmp_ds = Path("/tmp/vp_pack_build")
    if tmp_ds.exists():
        shutil.rmtree(tmp_ds)

    features = {
        "observation.images.camera1": {
            "dtype": "video",
            "shape": (SIZE, SIZE, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.camera2": {
            "dtype": "video",
            "shape": (SIZE, SIZE, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": ["state"],
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["action"],
        },
    }

    t0 = perf_counter()
    print(f"PACKING {len(ep_files)} episodes (attempts={total_attempts}) into {dataset_name}...", flush=True)
    ds = LeRobotDataset.create(
        repo_id=f"local/{dataset_name}",
        fps=20,
        robot_type="panda",
        features=features,
        root=str(tmp_ds),
        use_videos=True,
        vcodec="h264",
        streaming_encoding=True,
        batch_encoding_size=1,
        encoder_threads=12,
    )
    total_frames = 0
    for i, ep_path in enumerate(ep_files):
        data = np.load(str(ep_path), allow_pickle=False)
        cam1 = data["cam1"]
        cam2 = data["cam2"]
        st = data["state"]
        ac = data["action"]
        for t in range(len(ac)):
            ds.add_frame(
                {
                    "observation.images.camera1": cam1[t],
                    "observation.images.camera2": cam2[t],
                    "observation.state": st[t],
                    "action": ac[t],
                    "task": FIXED_VP_PROMPT,
                }
            )
        ds.save_episode()
        total_frames += len(ac)
        if (i + 1) % 100 == 0 or (i + 1) == len(ep_files):
            print(f"PACKED {i + 1}/{len(ep_files)} frames={total_frames} elapsed={perf_counter() - t0:.1f}s", flush=True)

    ds.finalize()
    pack_sec = round(perf_counter() - t0, 1)

    model_dir = Path("/vol/models/smolvla_libero_plus")
    if not (model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors").exists():
        raise FileNotFoundError(f"Missing smolvla_libero_plus normalizer under {model_dir}")
    frozen = _patch_frozen_stats_plus(tmp_ds, model_dir)

    # Sanity grid across all encountered SKUs.
    grid_path = tmp_ds / f"sanity_grid_{dataset_name}.png"
    make_sanity_grid(snaps_by_sku, grid_path)

    # PyAV reload check on first and last episode.
    chk = LeRobotDataset(
        f"local/{dataset_name}",
        root=str(tmp_ds),
        episodes=[0, len(ep_files) - 1],
        video_backend="pyav",
    )
    item0 = chk[0]
    item_last = chk[len(chk) - 1]
    sample_check = {
        "checked_episodes": [0, len(ep_files) - 1],
        "checked_len": len(chk),
        "keys": sorted(item0.keys()),
        "task": str(item0.get("task")),
        "state_shape": list(item0["observation.state"].shape),
        "action_shape": list(item0["action"].shape),
        "cam1_shape": list(item0["observation.images.camera1"].shape),
        "cam2_shape": list(item0["observation.images.camera2"].shape),
        "last_finite": bool(np.isfinite(item_last["action"].numpy()).all()),
        "total_episodes": len(ep_files),
        "total_frames": total_frames,
    }

    summary = {
        "dataset_name": dataset_name,
        "codec": "h264",
        "fixed_prompt": FIXED_VP_PROMPT,
        "train_states_pool": list(TRAIN_STATES),
        "forbidden_states": list(FORBIDDEN_STATES),
        "saved_episodes": len(ep_files),
        "swap_episodes": total_swap,
        "total_frames": total_frames,
        "attempts": total_attempts,
        "raw_success_rate_pct": round(100.0 * len(ep_files) / max(total_attempts, 1), 1),
        "pack_seconds": pack_sec,
        "per_sku": dict(sorted(per_sku.items())),
        "per_task": per_task,
        "sanity_grid": grid_path.name,
        "reload_check": sample_check,
    }
    (tmp_ds / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Move cleanly onto the persistent Modal volume.
    dest_dir = Path(f"/vol/datasets/{dataset_name}")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(tmp_ds, dest_dir)

    manifest = {
        "base_model": "plus",
        "model_dir": str(model_dir),
        "vlm_dir": "/vol/models/smolvlm2_video",
        "dataset_root": str(dest_dir),
        "frozen_stats": frozen,
        "sample_check": sample_check,
    }
    Path(f"/vol/datasets/{dataset_name}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    vol.commit()
    print("PACK_DONE:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    per_task: int = 120,
    n_shards: int = 4,
    dataset_name: str = "vp_vla_1200",
    shards_subdir: str = "vp_shards_1200",
    wrist_marker: bool = False,
    recovery_prob: float = 0.0,
    close_steps: int = 15,
    descend_max_norm: float = 0.45,
    max_steps: int = 230,
):
    if mode == "smoke":
        res = generate_task_shard.remote(
            task_id=0,
            per_shard=2,
            out_subdir="vp_shards_smoke",
            jitter_px=2.0,
            descend_max_norm=descend_max_norm,
            close_steps=close_steps,
            hover_xy_jitter=0.006,
            shard_idx=0,
            n_shards=1,
            wrist_marker=wrist_marker,
            recovery_prob=recovery_prob,
            max_steps=max_steps,
        )
        print("SMOKE_DONE:", json.dumps(res, indent=2))
    elif mode == "full":
        assert per_task % n_shards == 0, f"per_task ({per_task}) must be divisible by n_shards ({n_shards})"
        per_shard = per_task // n_shards
        jobs = [
            (
                tid,
                per_shard,
                shards_subdir,
                2.0,
                descend_max_norm,
                close_steps,
                0.006,
                sidx,
                n_shards,
                wrist_marker,
                recovery_prob,
                max_steps,
            )
            for tid in range(10)
            for sidx in range(n_shards)
        ]
        print(
            f"LAUNCHING {len(jobs)} parallel Modal CPU shards ({per_shard} eps/shard = {len(jobs) * per_shard} total, "
            f"wrist_marker={wrist_marker}, recovery_prob={recovery_prob}, close_steps={close_steps})...",
            flush=True,
        )
        results = list(generate_task_shard.starmap(jobs))
        tot_saved = sum(r["saved"] for r in results)
        tot_att = sum(r["attempts"] for r in results)
        print(
            f"ALL_{len(jobs)}_SHARDS_DONE: saved={tot_saved} attempts={tot_att} "
            f"raw_sr={100.0 * tot_saved / max(tot_att, 1):.1f}%",
            flush=True,
        )
        packed = pack_vp_dataset.remote(shards_subdir, dataset_name)
        print("DATAGEN_COMPLETE:", json.dumps(packed, indent=2))
    elif mode == "pack-only":
        packed = pack_vp_dataset.remote(shards_subdir, dataset_name)
        print("DATAGEN_COMPLETE:", json.dumps(packed, indent=2))
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'smoke', 'full', or 'pack-only'")
