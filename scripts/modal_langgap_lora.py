"""Prepare pinned LangGap data/models and run SmolVLA LoRA training on Modal L4."""

import json
from pathlib import Path

import modal


VOLUME_NAME = "vla-jetson-langgap"
BASE_MODEL_REPO = "HuggingFaceVLA/smolvla_libero"
BASE_MODEL_REV = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
VLM_REPO = "HuggingFaceTB/SmolVLM2-500M-Instruct"
VLM_REV = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
DATASET_REPO = "YC11Hou/langgap_full"
DATASET_REV = "5283f87d62450ab9a2479241845cd41ab698958d"

DEFAULT_TARGET_MODULES = r"model\.vlm_with_expert\.lm_expert\..*\.(q_proj|v_proj)"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.7.1",
        "torchvision==0.22.1",
        "lerobot[smolvla]==0.4.4",
        "peft==0.18.1",
        "pyarrow",
        "av",
        "huggingface_hub",
        "safetensors",
        "num2words",
    )
)

app = modal.App("vla-jetson-langgap-lora")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _patch_frozen_stats(dataset_root: Path, model_dir: Path) -> dict:
    from safetensors import safe_open

    stats_path = dataset_root / "meta" / "stats.json"
    backup_path = dataset_root / "meta" / "stats_upstream.json"
    if not backup_path.exists():
        backup_path.write_text(stats_path.read_text(encoding="utf-8"), encoding="utf-8")
    stats = json.loads(backup_path.read_text(encoding="utf-8"))

    pre_file = model_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"
    post_file = model_dir / "policy_postprocessor_step_1_unnormalizer_processor.safetensors"
    frozen = {}
    with safe_open(str(pre_file), framework="numpy") as f:
        for k in ("observation.state.mean", "observation.state.std"):
            frozen[k] = f.get_tensor(k).astype("float64").tolist()
    with safe_open(str(post_file), framework="numpy") as f:
        for k in ("action.mean", "action.std"):
            frozen[k] = f.get_tensor(k).astype("float64").tolist()

    stats["observation.state"]["mean"] = frozen["observation.state.mean"]
    stats["observation.state"]["std"] = frozen["observation.state.std"]
    stats["action"]["mean"] = frozen["action.mean"]
    stats["action"]["std"] = frozen["action.std"]
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return frozen


def _select_balanced_episodes(dataset_root: Path, ext_per_task: int = 30, stock_per_task: int = 4) -> dict:
    import numpy as np
    import pyarrow.parquet as pq

    tasks_df = pq.read_table(dataset_root / "meta" / "tasks.parquet").to_pandas()
    task_map = {int(row["task_index"]): str(idx) for idx, row in tasks_df.iterrows()}

    shard = pq.read_table(
        dataset_root / "data" / "chunk-000" / "file-000.parquet",
        columns=["episode_index", "task_index"],
    ).to_pandas()
    ep_task = shard.groupby("episode_index")["task_index"].agg(["min", "max"])
    if not (ep_task["min"] == ep_task["max"]).all():
        raise ValueError("Episode spans multiple task_index values")
    ep_task_map = ep_task["min"].astype(int).sort_index()

    rng = np.random.default_rng(42)
    selected: list[int] = []
    held_out_ext: dict[str, list[int]] = {}
    counts: dict[str, int] = {}

    for tid in list(range(20, 30)):
        eps = sorted(ep_task_map[ep_task_map == tid].index.astype(int).tolist())
        chosen = sorted(rng.choice(eps, size=min(stock_per_task, len(eps)), replace=False).tolist())
        selected.extend(chosen)
        counts[str(tid)] = len(chosen)

    for tid in (52, 53, 54, 55):
        eps = sorted(ep_task_map[ep_task_map == tid].index.astype(int).tolist())
        perm = rng.permutation(eps).tolist()
        chosen = sorted(perm[: min(ext_per_task, len(perm))])
        selected.extend(chosen)
        held_out_ext[str(tid)] = sorted(perm[min(ext_per_task, len(perm)) :])
        counts[str(tid)] = len(chosen)

    selected = sorted(set(selected))
    return {
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REV,
        "seed": 42,
        "ext_per_task": ext_per_task,
        "stock_per_task": stock_per_task,
        "selected_episodes": selected,
        "selected_count": len(selected),
        "counts_by_task": counts,
        "task_names": {str(tid): task_map[tid] for tid in list(range(20, 30)) + [52, 53, 54, 55]},
        "held_out_ext_episode_counts": {k: len(v) for k, v in held_out_ext.items()},
    }


@app.function(image=image, volumes={"/vol": vol}, cpu=4, memory=16384, timeout=1800)
def prepare_assets(ext_per_task: int = 30, stock_per_task: int = 4) -> dict:
    from huggingface_hub import snapshot_download
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    model_dir = Path("/vol/models/smolvla_libero")
    vlm_dir = Path("/vol/models/smolvlm2")
    dataset_root = Path("/vol/datasets/langgap_full")

    if not (model_dir / "model.safetensors").exists():
        print("Downloading pinned SmolVLA LIBERO base...", flush=True)
        snapshot_download(BASE_MODEL_REPO, revision=BASE_MODEL_REV, local_dir=str(model_dir))
    if not (vlm_dir / "config.json").exists() or not any(vlm_dir.glob("*.safetensors")):
        print("Downloading pinned SmolVLM2-500M-Instruct full bootstrap...", flush=True)
        snapshot_download(
            VLM_REPO,
            revision=VLM_REV,
            local_dir=str(vlm_dir),
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*"],
        )
    if not (dataset_root / "meta" / "info.json").exists():
        print("Downloading pinned YC11Hou/langgap_full...", flush=True)
        snapshot_download(
            DATASET_REPO,
            revision=DATASET_REV,
            repo_type="dataset",
            local_dir=str(dataset_root),
        )

    frozen = _patch_frozen_stats(dataset_root, model_dir)
    manifest = _select_balanced_episodes(dataset_root, ext_per_task=ext_per_task, stock_per_task=stock_per_task)
    manifest["frozen_stats"] = frozen
    manifest_path = Path("/vol/datasets/langgap-object-manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Quick load check on one counterfactual episode with PyAV.
    sample_ep = manifest["selected_episodes"][-1]
    ds = LeRobotDataset(
        "local/langgap-object-train",
        root=str(dataset_root),
        episodes=[sample_ep],
        video_backend="pyav",
    )
    item = ds[0]
    manifest["sample_check"] = {
        "episode": sample_ep,
        "len": len(ds),
        "keys": sorted(item.keys()),
        "task": str(item.get("task")),
        "state_shape": list(item["observation.state"].shape),
        "action_shape": list(item["action"].shape),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(json.dumps(manifest["sample_check"], indent=2), flush=True)
    return {
        "selected_count": manifest["selected_count"],
        "counts_by_task": manifest["counts_by_task"],
        "sample_check": manifest["sample_check"],
    }


@app.function(image=image, volumes={"/vol": vol}, gpu="L4", cpu=4, memory=16384, timeout=3600)
def train_lora(
    run_name: str,
    steps: int,
    save_freq: int,
    rank: int = 4,
    batch_size: int = 1,
    lr: float = 3e-4,
    warmup_steps: int = 25,
    decay_lr: float = 3e-5,
    target_modules: str = DEFAULT_TARGET_MODULES,
    train_expert_only: bool = True,
    ext_per_task: int = 30,
    stock_per_task: int = 4,
    manifest_name: str = "langgap-object-manifest.json",
) -> dict:
    import os
    import re
    import subprocess
    import threading
    import time
    import numpy as np
    from safetensors import safe_open

    model_dir = Path("/vol/models/smolvla_libero")
    vlm_dir = Path("/vol/models/smolvlm2")
    dataset_root = Path("/vol/datasets/langgap_full")
    manifest_path = Path(f"/vol/datasets/{manifest_name}")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        base_manifest = json.loads(Path("/vol/datasets/langgap-object-manifest.json").read_text(encoding="utf-8"))
        manifest = _select_balanced_episodes(dataset_root, ext_per_task=ext_per_task, stock_per_task=stock_per_task)
        manifest["frozen_stats"] = base_manifest["frozen_stats"]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        vol.commit()
    out_dir = Path(f"/vol/runs/{run_name}")
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)

    cfg = {
        "dataset": {
            "repo_id": "local/langgap-object-train",
            "root": str(dataset_root),
            "episodes": manifest["selected_episodes"],
            "video_backend": "pyav",
        },
        "job_name": run_name,
        "output_dir": str(out_dir),
        "seed": 42,
        "batch_size": batch_size,
        "num_workers": 4 if batch_size >= 8 else 2,
        "steps": steps,
        "eval_freq": 0,
        "log_freq": 50 if steps >= 500 else (10 if steps >= 50 else 5),
        "save_freq": save_freq,
        "save_checkpoint": True,
        "use_policy_training_preset": True,
        "wandb": {"enable": False},
        "peft": {
            "method_type": "LORA",
            "r": rank,
            "target_modules": target_modules,
            "full_training_modules": [],
        },
    }
    cfg_path = Path(f"/tmp/{run_name}.json")
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Sample peak GPU memory in background while lerobot-train runs.
    peak_mib = [0]
    stop_flag = threading.Event()

    def poll_gpu():
        while not stop_flag.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip()
                mib = int(out.splitlines()[0].strip())
                if mib > peak_mib[0]:
                    peak_mib[0] = mib
            except Exception:
                pass
            stop_flag.wait(1.0)

    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=5
    ).strip()

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["ACCELERATE_MIXED_PRECISION"] = "bf16"
    env["TOKENIZERS_PARALLELISM"] = "false"

    # Build an offline-safe policy view whose tokenizer_processor points at local /vol/models/smolvlm2.
    patched_model_dir = Path(f"/tmp/{run_name}_policy")
    if patched_model_dir.exists():
        import shutil
        shutil.rmtree(patched_model_dir)
    patched_model_dir.mkdir(parents=True)
    for item in model_dir.iterdir():
        if item.name == "policy_preprocessor.json":
            pre_cfg = json.loads(item.read_text(encoding="utf-8"))
            for step in pre_cfg.get("steps", []):
                if step.get("registry_name") == "tokenizer_processor":
                    step["config"]["tokenizer_name"] = str(vlm_dir)
            (patched_model_dir / item.name).write_text(json.dumps(pre_cfg, indent=2) + "\n", encoding="utf-8")
        else:
            (patched_model_dir / item.name).symlink_to(item)

    cmd = [
        "lerobot-train",
        f"--config_path={cfg_path}",
        f"--policy.path={patched_model_dir}",
        f"--policy.vlm_model_name={vlm_dir}",
        f"--policy.train_expert_only={'true' if train_expert_only else 'false'}",
        "--policy.push_to_hub=false",
        f"--policy.optimizer_lr={lr}",
        f"--policy.scheduler_warmup_steps={warmup_steps}",
        f"--policy.scheduler_decay_steps={steps}",
        f"--policy.scheduler_decay_lr={decay_lr}",
    ]

    log_lines: list[str] = []
    poller = threading.Thread(target=poll_gpu, daemon=True)
    poller.start()
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log_lines.append(line)
        rc = proc.wait()
    finally:
        stop_flag.set()
        poller.join(timeout=3)
    elapsed_sec = time.monotonic() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.log").write_text("".join(log_lines), encoding="utf-8")
    (out_dir / "run_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if rc != 0:
        vol.commit()
        raise RuntimeError(f"lerobot-train failed with exit code {rc}")

    # Parse logged losses and inspect final saved checkpoint.
    losses = []
    for line in log_lines:
        m = re.search(r"\bloss:([0-9eE.+-]+)", line)
        if m:
            losses.append(float(m.group(1)))

    last_ckpt = out_dir / "checkpoints" / "last" / "pretrained_model"
    if not last_ckpt.exists():
        ckpts = sorted((out_dir / "checkpoints").glob("*/pretrained_model"))
        if not ckpts:
            raise RuntimeError(f"No checkpoints found under {out_dir}/checkpoints")
        last_ckpt = ckpts[-1]

    adapter_file = last_ckpt / "adapter_model.safetensors"
    param_count = 0
    all_finite = True
    with safe_open(str(adapter_file), framework="numpy") as f:
        for k in f.keys():
            arr = f.get_tensor(k)
            param_count += int(arr.size)
            if not np.isfinite(arr).all():
                all_finite = False

    # Verify saved normalizer matches frozen base SmolVLA contract.
    frozen = manifest["frozen_stats"]
    stat_errs = {}
    pre_candidates = sorted(last_ckpt.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    post_candidates = sorted(last_ckpt.glob("policy_postprocessor_step_*_unnormalizer_processor.safetensors"))
    if pre_candidates:
        with safe_open(str(pre_candidates[0]), framework="numpy") as f:
            for k in ("observation.state.mean", "observation.state.std"):
                if k in f.keys():
                    stat_errs[k] = float(np.abs(f.get_tensor(k).astype("float64") - np.asarray(frozen[k])).max())
    if post_candidates:
        with safe_open(str(post_candidates[0]), framework="numpy") as f:
            for k in ("action.mean", "action.std"):
                if k in f.keys():
                    stat_errs[k] = float(np.abs(f.get_tensor(k).astype("float64") - np.asarray(frozen[k])).max())

    # Estimate Modal L4 cost (~$0.80/hr).
    est_cost_usd = elapsed_sec / 3600.0 * 0.80
    summary = {
        "run_name": run_name,
        "gpu": gpu_name,
        "steps": steps,
        "save_freq": save_freq,
        "rank": rank,
        "batch_size": batch_size,
        "lr": lr,
        "warmup_steps": warmup_steps,
        "decay_lr": decay_lr,
        "target_modules": target_modules,
        "train_expert_only": train_expert_only,
        "manifest_name": manifest_name,
        "selected_episodes": manifest["selected_count"],
        "elapsed_sec": round(elapsed_sec, 2),
        "sec_per_step": round(elapsed_sec / max(steps, 1), 3),
        "peak_gpu_mib": peak_mib[0],
        "est_gpu_cost_usd": round(est_cost_usd, 4),
        "adapter_param_count": param_count,
        "adapter_all_finite": all_finite,
        "normalizer_max_abs_diff": stat_errs,
        "losses": losses,
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "all_losses_finite": all(np.isfinite(x) for x in losses) if losses else False,
        "last_checkpoint": str(last_ckpt),
    }
    (out_dir / "run-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print("RUN_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(image=image, volumes={"/vol": vol}, gpu="A100-80GB", cpu=8, memory=32768, timeout=10800)
def train_full_ft(
    run_name: str,
    steps: int,
    save_freq: int,
    batch_size: int = 32,
    lr: float = 5e-5,
    warmup_steps: int = 200,
    decay_lr: float = 2.5e-6,
    manifest_name: str = "langgap-object-manifest-balanced.json",
    hflip_task_ids: list[int] | None = None,
    paraphrase_prompts: bool = False,
    color_jitter: bool = False,
    freeze_vision_encoder: bool = True,
    ext_per_task: int = 75,
    stock_per_task: int = 30,
) -> dict:
    import os
    import re
    import shutil
    import subprocess
    import threading
    import time
    import numpy as np
    import torch
    from safetensors import safe_open

    model_dir = Path("/vol/models/smolvla_libero")
    vlm_dir = Path("/vol/models/smolvlm2")
    dataset_root = Path("/vol/datasets/langgap_full")
    manifest_path = Path(f"/vol/datasets/{manifest_name}")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        base_manifest = json.loads(Path("/vol/datasets/langgap-object-manifest.json").read_text(encoding="utf-8"))
        manifest = _select_balanced_episodes(dataset_root, ext_per_task=ext_per_task, stock_per_task=stock_per_task)
        manifest["frozen_stats"] = base_manifest["frozen_stats"]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        vol.commit()

    out_dir = Path(f"/vol/runs/{run_name}")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    cfg = {
        "dataset": {
            "repo_id": "local/langgap-object-train",
            "root": str(dataset_root),
            "episodes": manifest["selected_episodes"],
            "video_backend": "pyav",
        },
        "job_name": run_name,
        "output_dir": str(out_dir),
        "seed": 42,
        "batch_size": batch_size,
        "num_workers": 2 if steps <= 50 else 6,
        "steps": steps,
        "eval_freq": 0,
        "log_freq": 50 if steps >= 500 else 5,
        "save_freq": save_freq,
        "save_checkpoint": True,
        "use_policy_training_preset": True,
        "wandb": {"enable": False},
    }
    cfg_path = Path(f"/tmp/{run_name}.json")
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Sample peak GPU memory in background while lerobot-train runs.
    peak_mib = [0]
    stop_flag = threading.Event()

    def poll_gpu():
        while not stop_flag.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip()
                mib = int(out.splitlines()[0].strip())
                if mib > peak_mib[0]:
                    peak_mib[0] = mib
            except Exception:
                pass
            stop_flag.wait(1.0)

    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=5
    ).strip()

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["ACCELERATE_MIXED_PRECISION"] = "bf16"
    env["TOKENIZERS_PARALLELISM"] = "false"

    # Build an offline-safe policy view whose tokenizer_processor points at local /vol/models/smolvlm2.
    patched_model_dir = Path(f"/tmp/{run_name}_policy")
    if patched_model_dir.exists():
        shutil.rmtree(patched_model_dir)
    patched_model_dir.mkdir(parents=True)
    for item in model_dir.iterdir():
        if item.name == "policy_preprocessor.json":
            pre_cfg = json.loads(item.read_text(encoding="utf-8"))
            for step in pre_cfg.get("steps", []):
                if step.get("registry_name") == "tokenizer_processor":
                    step["config"]["tokenizer_name"] = str(vlm_dir)
            (patched_model_dir / item.name).write_text(json.dumps(pre_cfg, indent=2) + "\n", encoding="utf-8")
        else:
            (patched_model_dir / item.name).symlink_to(item)

    use_wrapper = bool(hflip_task_ids or paraphrase_prompts or color_jitter)
    train_args = [
        f"--config_path={cfg_path}",
        f"--policy.path={patched_model_dir}",
        f"--policy.vlm_model_name={vlm_dir}",
        "--policy.load_vlm_weights=false",
        f"--policy.freeze_vision_encoder={'true' if freeze_vision_encoder else 'false'}",
        "--policy.train_expert_only=false",
        "--policy.push_to_hub=false",
        f"--policy.optimizer_lr={lr}",
        f"--policy.scheduler_warmup_steps={warmup_steps}",
        f"--policy.scheduler_decay_steps={steps}",
        f"--policy.scheduler_decay_lr={decay_lr}",
    ]
    if use_wrapper:
        launcher_path = Path(f"/tmp/{run_name}_launcher.py")
        hflip_json = json.dumps(sorted(set(hflip_task_ids or [])))
        launcher_code = f'''import os
import random
import re
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts import lerobot_train

HFLIP_SET = set({hflip_json})
PARAPHRASE = {bool(paraphrase_prompts)!r}
COLOR_JITTER = {bool(color_jitter)!r}
CAM_KEYS = ("observation.images.image", "observation.images.image2")
OBJ_RE = re.compile(r"^(?:pick up the|pick the)\\s+(.+?)\\s+and place it in the basket$", re.IGNORECASE)
TEMPLATES = (
    "pick up the {{obj}} and place it in the basket",
    "Pick the {{obj}} and place it in the basket",
    "Pick up the {{obj}} and put it in the basket",
    "grab the {{obj}} and put it in the basket",
    "Grab the {{obj}} and drop it into the basket",
    "take the {{obj}} and place it in the basket",
    "take the {{obj}} and put it into the basket",
    "place the {{obj}} in the basket",
    "put the {{obj}} into the basket",
    "move the {{obj}} into the basket",
    "lift the {{obj}} and place it inside the basket",
    "get the {{obj}} and put it inside the basket",
)

_orig_getitem = LeRobotDataset.__getitem__
_checked_shape = False
_seen_hflip = 0
_seen_normal = 0


def _wrapped_getitem(self, idx):
    global _checked_shape, _seen_hflip, _seen_normal
    item = _orig_getitem(self, idx)
    tid = int(item["task_index"].item())
    did_hflip = tid in HFLIP_SET
    if did_hflip:
        for k in CAM_KEYS:
            if k in item:
                t = item[k]
                if not _checked_shape:
                    assert tuple(t.shape[-3:]) == (3, 256, 256), f"Unexpected shape for {{k}}: {{tuple(t.shape)}}"
                item[k] = torch.flip(t, dims=[-1])
    elif not _checked_shape:
        for k in CAM_KEYS:
            if k in item:
                t = item[k]
                assert tuple(t.shape[-3:]) == (3, 256, 256), f"Unexpected shape for {{k}}: {{tuple(t.shape)}}"
    _checked_shape = True

    if COLOR_JITTER:
        gain = random.uniform(0.85, 1.15)
        bias = random.uniform(-0.08, 0.08)
        for k in CAM_KEYS:
            if k in item:
                item[k] = (item[k] * gain + bias).clamp(0.0, 1.0)

    orig_task = item["task"]
    if PARAPHRASE:
        m = OBJ_RE.match(str(orig_task).strip())
        if not m:
            raise ValueError(f"Unmatched task string for paraphrase (tid={{tid}}): {{orig_task!r}}")
        obj = m.group(1).strip()
        item["task"] = random.choice(TEMPLATES).format(obj=obj)

    if (did_hflip and _seen_hflip < 3) or (not did_hflip and _seen_normal < 3):
        if did_hflip:
            _seen_hflip += 1
        else:
            _seen_normal += 1
        img0 = item["observation.images.image"]
        print(
            f"[WRAPPER pid={{os.getpid()}}] tid={{tid}} hflip={{did_hflip}} "
            f"shape={{tuple(img0.shape)}} range=[{{float(img0.min()):.3f}},{{float(img0.max()):.3f}}] "
            f"task={{orig_task!r}} -> {{item['task']!r}}",
            flush=True,
        )
    return item


LeRobotDataset.__getitem__ = _wrapped_getitem

if __name__ == "__main__":
    lerobot_train.main()
'''
        launcher_path.write_text(launcher_code, encoding="utf-8")
        cmd = ["python", str(launcher_path), *train_args]
    else:
        cmd = ["lerobot-train", *train_args]

    log_lines: list[str] = []
    poller = threading.Thread(target=poll_gpu, daemon=True)
    poller.start()
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log_lines.append(line)
        rc = proc.wait()
    finally:
        stop_flag.set()
        poller.join(timeout=3)
    elapsed_sec = time.monotonic() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.log").write_text("".join(log_lines), encoding="utf-8")
    (out_dir / "run_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if rc != 0:
        vol.commit()
        raise RuntimeError(f"lerobot-train failed with exit code {rc}")

    # Parse logged losses and inspect final saved checkpoint.
    losses = []
    for line in log_lines:
        m = re.search(r"\bloss:([0-9eE.+-]+)", line)
        if m:
            losses.append(float(m.group(1)))

    last_ckpt = out_dir / "checkpoints" / "last" / "pretrained_model"
    if not last_ckpt.exists():
        ckpts = sorted((out_dir / "checkpoints").glob("*/pretrained_model"))
        if not ckpts:
            raise RuntimeError(f"No checkpoints found under {out_dir}/checkpoints")
        last_ckpt = ckpts[-1]

    # Use framework="pt" because base model.safetensors may contain bfloat16 tensors unsupported by numpy.
    base_weights_file = model_dir / "model.safetensors"
    ft_weights_file = last_ckpt / "model.safetensors"
    total_params = 0
    changed_params = 0
    all_finite = True
    delta_by_group = {
        "vision_model": 0.0,
        "vlm_text_and_connector": 0.0,
        "lm_expert": 0.0,
        "other_heads": 0.0,
    }
    saved_dtypes: set[str] = set()

    def _classify_key(key: str) -> str:
        if "vision_model" in key:
            return "vision_model"
        if "lm_expert" in key:
            return "lm_expert"
        if "vlm.model.text_model" in key or "vlm.model.connector" in key or "vlm.lm_head" in key:
            return "vlm_text_and_connector"
        return "other_heads"

    with safe_open(str(base_weights_file), framework="pt") as fb, safe_open(str(ft_weights_file), framework="pt") as ff:
        base_keys = set(fb.keys())
        ft_keys = set(ff.keys())
        if base_keys != ft_keys:
            missing = sorted(base_keys - ft_keys)[:5]
            extra = sorted(ft_keys - base_keys)[:5]
            raise RuntimeError(f"Key mismatch in saved model.safetensors: missing={missing}, extra={extra}")
        for k in sorted(ft_keys):
            tf = ff.get_tensor(k)
            saved_dtypes.add(str(tf.dtype))
            total_params += int(tf.numel())
            tf32 = tf.float()
            if not torch.isfinite(tf32).all().item():
                all_finite = False
            tb32 = fb.get_tensor(k).float()
            diff = float((tf32 - tb32).abs().max().item())
            grp = _classify_key(k)
            if diff > delta_by_group[grp]:
                delta_by_group[grp] = diff
            if diff > 0.0:
                changed_params += int(tf.numel())

    # Verify saved normalizer matches frozen base SmolVLA contract.
    frozen = manifest["frozen_stats"]
    stat_errs = {}
    pre_candidates = sorted(last_ckpt.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    post_candidates = sorted(last_ckpt.glob("policy_postprocessor_step_*_unnormalizer_processor.safetensors"))
    if pre_candidates:
        with safe_open(str(pre_candidates[0]), framework="numpy") as f:
            for k in ("observation.state.mean", "observation.state.std"):
                if k in f.keys():
                    stat_errs[k] = float(np.abs(f.get_tensor(k).astype("float64") - np.asarray(frozen[k])).max())
    if post_candidates:
        with safe_open(str(post_candidates[0]), framework="numpy") as f:
            for k in ("action.mean", "action.std"):
                if k in f.keys():
                    stat_errs[k] = float(np.abs(f.get_tensor(k).astype("float64") - np.asarray(frozen[k])).max())

    saved_ckpts = sorted(str(p) for p in (out_dir / "checkpoints").glob("*/pretrained_model") if p.parent.name != "last")

    # Estimate Modal A100 cost (~$2.50/hr for 80GB, ~$2.10/hr for 40GB).
    hourly_rate = 2.50 if "80GB" in gpu_name else 2.10
    est_cost_usd = elapsed_sec / 3600.0 * hourly_rate
    summary = {
        "run_name": run_name,
        "mode": "full_ft",
        "gpu": gpu_name,
        "steps": steps,
        "save_freq": save_freq,
        "batch_size": batch_size,
        "lr": lr,
        "warmup_steps": warmup_steps,
        "decay_lr": decay_lr,
        "load_vlm_weights": False,
        "freeze_vision_encoder": bool(freeze_vision_encoder),
        "train_expert_only": False,
        "ext_per_task": ext_per_task,
        "stock_per_task": stock_per_task,
        "mixed_precision": "bf16",
        "hflip_task_ids": sorted(set(hflip_task_ids or [])),
        "paraphrase_prompts": bool(paraphrase_prompts),
        "color_jitter": bool(color_jitter),
        "manifest_name": manifest_name,
        "selected_episodes": manifest["selected_count"],
        "elapsed_sec": round(elapsed_sec, 2),
        "sec_per_step": round(elapsed_sec / max(steps, 1), 3),
        "peak_gpu_mib": peak_mib[0],
        "est_gpu_cost_usd": round(est_cost_usd, 4),
        "total_param_count": total_params,
        "changed_param_count": changed_params,
        "saved_dtypes": sorted(saved_dtypes),
        "weights_all_finite": all_finite,
        "delta_by_group": delta_by_group,
        "normalizer_max_abs_diff": stat_errs,
        "losses": losses,
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "all_losses_finite": all(np.isfinite(x) for x in losses) if losses else False,
        "checkpoints": saved_ckpts,
        "last_checkpoint": str(last_ckpt),
    }
    (out_dir / "run-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print("RUN_SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(mode: str = "prepare", steps: int = 500, rank: int = 4, batch_size: int = 1, lr: float = 3e-4):
    if mode == "prepare":
        res = prepare_assets.remote()
        print("PREPARE_DONE:", json.dumps(res, indent=2))
    elif mode == "smoke":
        res = train_lora.remote(
            run_name="smoke-20",
            steps=20,
            save_freq=20,
            rank=rank,
            batch_size=batch_size,
            lr=lr,
            warmup_steps=5,
            decay_lr=lr * 0.1,
        )
        print("SMOKE_DONE:", json.dumps(res, indent=2))
    elif mode == "pilot":
        res = train_lora.remote(
            run_name=f"pilot-r{rank}",
            steps=steps,
            save_freq=max(steps // 2, 1),
            rank=rank,
            batch_size=batch_size,
            lr=lr,
            warmup_steps=25,
            decay_lr=lr * 0.1,
        )
        print("PILOT_DONE:", json.dumps(res, indent=2))
    elif mode == "pilot_v2":
        res = train_lora.remote(
            run_name="pilot-r16-vlm-b16",
            steps=1500,
            save_freq=750,
            rank=16,
            batch_size=16,
            lr=1e-4,
            warmup_steps=100,
            decay_lr=1e-5,
            target_modules=r"model\.vlm_with_expert\.(vlm\.model\.text_model|lm_expert)\..*\.(q_proj|v_proj)",
            train_expert_only=False,
            ext_per_task=75,
            stock_per_task=30,
            manifest_name="langgap-object-manifest-balanced.json",
        )
        print("PILOT_V2_DONE:", json.dumps(res, indent=2))
    elif mode == "fullft_smoke":
        res = train_full_ft.remote(
            run_name="fullft-smoke-20",
            steps=20,
            save_freq=20,
            batch_size=32,
            lr=5e-5,
            warmup_steps=5,
            decay_lr=5e-6,
        )
        print("FULLFT_SMOKE_DONE:", json.dumps(res, indent=2))
    elif mode == "fullft":
        res = train_full_ft.remote(
            run_name="fullft-vlm-exp-b32-e2",
            steps=5312,
            save_freq=2656,
            batch_size=32,
            lr=5e-5,
            warmup_steps=200,
            decay_lr=2.5e-6,
        )
        print("FULLFT_DONE:", json.dumps(res, indent=2))
    elif mode == "fullft_v2_smoke":
        res = train_full_ft.remote(
            run_name="fullft-v2-smoke-20",
            steps=20,
            save_freq=20,
            batch_size=32,
            lr=5e-5,
            warmup_steps=5,
            decay_lr=5e-6,
            hflip_task_ids=[52, 53, 54, 55],
            paraphrase_prompts=True,
            color_jitter=True,
        )
        print("FULLFT_V2_SMOKE_DONE:", json.dumps(res, indent=2))
    elif mode == "fullft_v2":
        res = train_full_ft.remote(
            run_name="fullft-vlm-exp-b32-e2-hflip-para",
            steps=5312,
            save_freq=2656,
            batch_size=32,
            lr=5e-5,
            warmup_steps=200,
            decay_lr=2.5e-6,
            hflip_task_ids=[52, 53, 54, 55],
            paraphrase_prompts=True,
            color_jitter=True,
        )
        print("FULLFT_V2_DONE:", json.dumps(res, indent=2))
    elif mode == "fullft_v3_smoke":
        res = train_full_ft.remote(
            run_name="fullft-v3-smoke-20",
            steps=20,
            save_freq=20,
            batch_size=32,
            lr=8e-5,
            warmup_steps=5,
            decay_lr=8e-6,
            freeze_vision_encoder=False,
            ext_per_task=150,
            stock_per_task=30,
            manifest_name="langgap-object-manifest-full150.json",
            hflip_task_ids=[52, 53, 54, 55],
            paraphrase_prompts=True,
            color_jitter=True,
        )
        print("FULLFT_V3_SMOKE_DONE:", json.dumps(res, indent=2))
    elif mode == "fullft_v3":
        res = train_full_ft.remote(
            run_name="fullft-unfrozen-150ext-b32-6k",
            steps=6000,
            save_freq=3000,
            batch_size=32,
            lr=8e-5,
            warmup_steps=250,
            decay_lr=4e-6,
            freeze_vision_encoder=False,
            ext_per_task=150,
            stock_per_task=30,
            manifest_name="langgap-object-manifest-full150.json",
            hflip_task_ids=[52, 53, 54, 55],
            paraphrase_prompts=True,
            color_jitter=True,
        )
        print("FULLFT_V3_DONE:", json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown mode: {mode}")
