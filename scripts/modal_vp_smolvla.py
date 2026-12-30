"""Prepare Visual-Prompted VLA assets and run SmolVLA-Plus fine-tuning on Modal A100."""

import json
from pathlib import Path

import modal


VOLUME_NAME = "vla-jetson-langgap"
PLUS_MODEL_REPO = "lerobot/smolvla_libero_plus"
PLUS_MODEL_REV = "bb424c8a430f"
BASE_MODEL_REPO = "lerobot/smolvla_base"
VLM_VIDEO_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

DATASET_TAR = "/vol/datasets/vp_vla_p2.tar"
DATASET_ROOT = "/vol/datasets/vp_vla_p2"
MANIFEST_PATH = "/vol/datasets/vp_vla_p2_manifest.json"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.7.1",
        "torchvision==0.22.1",
        "lerobot[smolvla]==0.4.4",
        "pyarrow",
        "av",
        "huggingface_hub",
        "safetensors",
        "num2words",
        "wandb",
    )
)

app = modal.App("vla-jetson-vp-smolvla")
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

    # Cross-check action stats against postprocessor step 0 unnormalizer.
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


def _extract_dataset_tar(tar_path: Path, dataset_root: Path) -> None:
    import shutil
    import tarfile

    if not tar_path.exists():
        raise FileNotFoundError(f"Missing dataset archive on volume: {tar_path}")

    if dataset_root.exists():
        shutil.rmtree(dataset_root)
    tmp_extract = dataset_root.parent / f"{dataset_root.name}_extract_tmp"
    if tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    tmp_extract.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {tar_path} ({tar_path.stat().st_size / (1024**2):.1f} MiB)...", flush=True)
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(tmp_extract)

    # Support archives containing either dataset/... or meta/info.json at top level.
    if (tmp_extract / "dataset" / "meta" / "info.json").exists():
        shutil.move(str(tmp_extract / "dataset"), str(dataset_root))
        shutil.rmtree(tmp_extract)
    elif (tmp_extract / "meta" / "info.json").exists():
        shutil.move(str(tmp_extract), str(dataset_root))
    else:
        children = sorted(p.name for p in tmp_extract.iterdir())
        raise RuntimeError(f"Could not find meta/info.json in extracted archive; top-level={children}")

    if not (dataset_root / "meta" / "info.json").exists():
        raise RuntimeError(f"Extraction succeeded but missing {dataset_root / 'meta' / 'info.json'}")


@app.function(image=image, volumes={"/vol": vol}, cpu=4, memory=16384, timeout=1800)
def prepare_vp_assets(base_model: str = "plus") -> dict:
    from huggingface_hub import snapshot_download
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if base_model == "plus":
        model_dir = Path("/vol/models/smolvla_libero_plus")
        if not (model_dir / "model.safetensors").exists():
            print(f"Downloading {PLUS_MODEL_REPO}@{PLUS_MODEL_REV}...", flush=True)
            snapshot_download(PLUS_MODEL_REPO, revision=PLUS_MODEL_REV, local_dir=str(model_dir))
    elif base_model == "base":
        model_dir = Path("/vol/models/smolvla_base")
        if not (model_dir / "model.safetensors").exists():
            print(f"Downloading {BASE_MODEL_REPO}...", flush=True)
            snapshot_download(BASE_MODEL_REPO, local_dir=str(model_dir))
    else:
        raise ValueError(f"Unknown base_model={base_model!r}; expected 'plus' or 'base'")

    vlm_dir = Path("/vol/models/smolvlm2_video")
    if not (vlm_dir / "config.json").exists() or not any(vlm_dir.glob("*.safetensors")):
        print(f"Downloading {VLM_VIDEO_REPO}...", flush=True)
        snapshot_download(
            VLM_VIDEO_REPO,
            local_dir=str(vlm_dir),
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*"],
        )

    dataset_root = Path(DATASET_ROOT)
    _extract_dataset_tar(Path(DATASET_TAR), dataset_root)

    frozen = _patch_frozen_stats_plus(dataset_root, model_dir)
    info = json.loads((dataset_root / "meta" / "info.json").read_text(encoding="utf-8"))

    ds = LeRobotDataset(
        "local/vp-vla-p2",
        root=str(dataset_root),
        episodes=[0],
        video_backend="pyav",
    )
    item = ds[0]
    sample_check = {
        "ep0_len": len(ds),
        "keys": sorted(item.keys()),
        "task": str(item.get("task")),
        "state_shape": list(item["observation.state"].shape),
        "action_shape": list(item["action"].shape),
        "cam1_shape": list(item["observation.images.camera1"].shape),
        "cam2_shape": list(item["observation.images.camera2"].shape),
        "total_episodes": info.get("total_episodes"),
        "total_frames": info.get("total_frames"),
    }

    manifest = {
        "base_model": base_model,
        "model_dir": str(model_dir),
        "vlm_dir": str(vlm_dir),
        "dataset_root": str(dataset_root),
        "frozen_stats": frozen,
        "sample_check": sample_check,
    }
    Path(MANIFEST_PATH).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print("SAMPLE_CHECK:", json.dumps(sample_check, indent=2), flush=True)
    return sample_check


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("wandb-secret")],
    gpu="A100-80GB",
    cpu=8,
    memory=32768,
    timeout=10800,
)
def train_vp_full_ft(
    run_name: str,
    steps: int,
    save_freq: int,
    batch_size: int = 32,
    lr: float = 5e-5,
    warmup_steps: int = 150,
    decay_lr: float = 2.5e-6,
    freeze_vision_encoder: bool = False,
    color_jitter: bool = False,
    base_model: str = "plus",
    dataset_name: str = "vp_vla_p2",
    init_checkpoint: str = "",
    seed: int = 42,
    ood_dr: bool = False,
    ood_dr_mode: str = "none",
    wandb_enable: bool = True,
    wandb_project: str = "vla-jetson-vp",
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

    if init_checkpoint:
        model_dir = Path(init_checkpoint)
        if not (model_dir / "model.safetensors").exists():
            raise FileNotFoundError(f"Missing init_checkpoint weights: {model_dir / 'model.safetensors'}")
    elif base_model == "plus":
        model_dir = Path("/vol/models/smolvla_libero_plus")
    elif base_model == "base":
        model_dir = Path("/vol/models/smolvla_base")
    else:
        raise ValueError(f"Unknown base_model={base_model!r}")

    vlm_dir = Path("/vol/models/smolvlm2_video")
    dataset_root = Path(f"/vol/datasets/{dataset_name}")
    manifest_file = Path(f"/vol/datasets/{dataset_name}_manifest.json")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    frozen = manifest["frozen_stats"]

    out_dir = Path(f"/vol/runs/{run_name}")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    cfg = {
        "dataset": {
            "repo_id": f"local/{dataset_name}",
            "root": str(dataset_root),
            "video_backend": "pyav",
        },
        "job_name": run_name,
        "output_dir": str(out_dir),
        "seed": seed,
        "batch_size": batch_size,
        "num_workers": 2 if steps <= 50 else 6,
        "steps": steps,
        "eval_freq": 0,
        "log_freq": 50 if steps >= 500 else 5,
        "save_freq": save_freq,
        "save_checkpoint": True,
        "use_policy_training_preset": True,
        "wandb": {
            "enable": bool(wandb_enable and os.environ.get("WANDB_API_KEY")),
            "project": wandb_project,
            "disable_artifact": True,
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

    # Build an offline-safe policy view pointing tokenizer_processor to local /vol/models/smolvlm2_video.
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

    eff_dr_mode = ood_dr_mode if ood_dr_mode != "none" else ("v1" if ood_dr else "none")
    if eff_dr_mode == "v2":
        launcher_path = Path(f"/tmp/{run_name}_launcher.py")
        launcher_code = '''import random
import torch
import torch.nn.functional as F
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts import lerobot_train

CAM_KEYS = ("observation.images.camera1", "observation.images.camera2")
_orig_getitem = LeRobotDataset.__getitem__

def _shift_img(img: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    if dy == 0 and dx == 0:
        return img
    h, w = img.shape[-2], img.shape[-1]
    pad_top = max(0, dy)
    pad_bot = max(0, -dy)
    pad_left = max(0, dx)
    pad_right = max(0, -dx)
    padded = F.pad(img.unsqueeze(0), (pad_left, pad_right, pad_top, pad_bot), mode="replicate").squeeze(0)
    return padded[:, pad_bot:pad_bot + h, pad_right:pad_right + w].contiguous()

def _marker_mask(img: torch.Tensor) -> torch.Tensor:
    m_mag = (img[0] > 0.85) & (img[1] < 0.25) & (img[2] > 0.85)
    m_grn = (img[0] < 0.25) & (img[1] > 0.85) & (img[2] < 0.25)
    return m_mag | m_grn

def _wrapped_getitem(self, idx):
    item = _orig_getitem(self, idx)
    # 1) Camera1 (agentview) integer shift +/-8px matching shift_8px OOD.
    if "observation.images.camera1" in item and random.random() < 0.35:
        item["observation.images.camera1"] = _shift_img(
            item["observation.images.camera1"], random.randint(-8, 8), random.randint(-8, 8)
        )
    # 2) Camera2 (wrist) ONLY tiny +/-2px jitter (never +/-8px, protects grasp centering!).
    if "observation.images.camera2" in item and random.random() < 0.20:
        item["observation.images.camera2"] = _shift_img(
            item["observation.images.camera2"], random.randint(-2, 2), random.randint(-2, 2)
        )
    # 3) Save crisp marker pixels on BOTH cameras before photometric noise.
    saved_orig = {}
    saved_mask = {}
    for k in CAM_KEYS:
        if k in item:
            saved_orig[k] = item[k].clone()
            saved_mask[k] = _marker_mask(saved_orig[k])
    # 4) Photometric gain + bias matching dark_0.65 / bright_1.35.
    if random.random() < 0.65:
        gain = random.uniform(0.60, 1.40)
        bias = random.uniform(-0.05, 0.05)
        for k in CAM_KEYS:
            if k in item:
                item[k] = (item[k] * gain + bias).clamp(0.0, 1.0)
    # 5) Gaussian noise matching noise_s10 (~0.039 in [0, 1]).
    if random.random() < 0.45:
        sigma = random.uniform(0.0, 0.045)
        for k in CAM_KEYS:
            if k in item:
                item[k] = (item[k] + torch.randn_like(item[k]) * sigma).clamp(0.0, 1.0)
    # 6) 50% of the time restore crisp marker pixels on top of perturbed camera1 & camera2.
    if random.random() < 0.50:
        for k in CAM_KEYS:
            if k in item:
                m = saved_mask[k]
                if m.any():
                    c = item[k]
                    c[:, m] = saved_orig[k][:, m]
                    item[k] = c
    return item

LeRobotDataset.__getitem__ = _wrapped_getitem

if __name__ == "__main__":
    lerobot_train.main()
'''
        launcher_path.write_text(launcher_code, encoding="utf-8")
        cmd = ["python", str(launcher_path), *train_args]
    elif eff_dr_mode == "v1":
        launcher_path = Path(f"/tmp/{run_name}_launcher.py")
        launcher_code = '''import random
import torch
import torch.nn.functional as F
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts import lerobot_train

CAM_KEYS = ("observation.images.camera1", "observation.images.camera2")
_orig_getitem = LeRobotDataset.__getitem__

def _shift_img(img: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    if dy == 0 and dx == 0:
        return img
    h, w = img.shape[-2], img.shape[-1]
    pad_top = max(0, dy)
    pad_bot = max(0, -dy)
    pad_left = max(0, dx)
    pad_right = max(0, -dx)
    padded = F.pad(img.unsqueeze(0), (pad_left, pad_right, pad_top, pad_bot), mode="replicate").squeeze(0)
    y0 = pad_bot
    x0 = pad_right
    return padded[:, y0:y0 + h, x0:x0 + w].contiguous()

def _wrapped_getitem(self, idx):
    item = _orig_getitem(self, idx)
    # 1) Shared integer pixel shift matching eval_ood_robustness shift_8px (shifts object + marker together).
    if random.random() < 0.35:
        dy = random.randint(-8, 8)
        dx = random.randint(-8, 8)
        for k in CAM_KEYS:
            if k in item:
                item[k] = _shift_img(item[k], dy, dx)

    # 2) Save crisp magenta-ring / green-dot mask on camera1 after shift.
    c1_orig = item["observation.images.camera1"].clone() if "observation.images.camera1" in item else None
    marker_mask = None
    if c1_orig is not None:
        m_mag = (c1_orig[0] > 0.85) & (c1_orig[1] < 0.25) & (c1_orig[2] > 0.85)
        m_grn = (c1_orig[0] < 0.25) & (c1_orig[1] > 0.85) & (c1_orig[2] < 0.25)
        marker_mask = m_mag | m_grn

    # 3) Photometric brightness gain + bias matching dark_0.65 / bright_1.35.
    if random.random() < 0.65:
        gain = random.uniform(0.60, 1.40)
        bias = random.uniform(-0.05, 0.05)
        for k in CAM_KEYS:
            if k in item:
                item[k] = (item[k] * gain + bias).clamp(0.0, 1.0)

    # 4) Gaussian noise matching noise_s10 (~0.039 in [0, 1]).
    if random.random() < 0.45:
        sigma = random.uniform(0.0, 0.045)
        for k in CAM_KEYS:
            if k in item:
                item[k] = (item[k] + torch.randn_like(item[k]) * sigma).clamp(0.0, 1.0)

    # 5) Half the time restore crisp marker pixels on top of perturbed camera1.
    if marker_mask is not None and random.random() < 0.50:
        c1 = item["observation.images.camera1"]
        c1[:, marker_mask] = c1_orig[:, marker_mask]
        item["observation.images.camera1"] = c1
    return item

LeRobotDataset.__getitem__ = _wrapped_getitem

if __name__ == "__main__":
    lerobot_train.main()
'''
        launcher_path.write_text(launcher_code, encoding="utf-8")
        cmd = ["python", str(launcher_path), *train_args]
    elif color_jitter:
        launcher_path = Path(f"/tmp/{run_name}_launcher.py")
        launcher_code = '''import random
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts import lerobot_train

CAM_KEYS = ("observation.images.camera1", "observation.images.camera2")
_orig_getitem = LeRobotDataset.__getitem__

def _wrapped_getitem(self, idx):
    item = _orig_getitem(self, idx)
    gain = random.uniform(0.80, 1.20)
    bias = random.uniform(-0.10, 0.10)
    for k in CAM_KEYS:
        if k in item:
            item[k] = (item[k] * gain + bias).clamp(0.0, 1.0)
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

    # Verify saved normalizer matches frozen base checkpoint contract.
    stat_errs = {}
    pre_candidates = sorted(last_ckpt.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    post_candidates = sorted(last_ckpt.glob("policy_postprocessor_step_*_unnormalizer_processor.safetensors"))
    if pre_candidates:
        with safe_open(str(pre_candidates[0]), framework="numpy") as f:
            for k in ("observation.state.mean", "observation.state.std", "action.mean", "action.std"):
                if k in f.keys():
                    stat_errs[f"pre:{k}"] = float(np.abs(f.get_tensor(k).astype("float64") - np.asarray(frozen[k])).max())
    if post_candidates:
        with safe_open(str(post_candidates[0]), framework="numpy") as f:
            for k in ("action.mean", "action.std"):
                if k in f.keys():
                    stat_errs[f"post:{k}"] = float(np.abs(f.get_tensor(k).astype("float64") - np.asarray(frozen[k])).max())

    saved_ckpts = sorted(str(p) for p in (out_dir / "checkpoints").glob("*/pretrained_model") if p.parent.name != "last")

    hourly_rate = 2.50 if "80GB" in gpu_name else 2.10
    est_cost_usd = elapsed_sec / 3600.0 * hourly_rate
    summary = {
        "run_name": run_name,
        "base_model": base_model,
        "init_checkpoint": init_checkpoint or None,
        "seed": seed,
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
        "color_jitter": bool(color_jitter),
        "ood_dr": bool(ood_dr),
        "ood_dr_mode": eff_dr_mode,
        "wandb_enable": bool(cfg["wandb"]["enable"]),
        "wandb_project": wandb_project,
        "mixed_precision": "bf16",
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
def main(
    mode: str = "prepare",
    steps: int = 2500,
    batch_size: int = 32,
    lr: float = 5e-5,
    warmup_steps: int = 150,
    decay_lr: float = 2.5e-6,
    run_name: str = "",
    base_model: str = "plus",
    color_jitter: bool = False,
    ood_dr: bool = False,
    ood_dr_mode: str = "none",
    dataset_name: str = "vp_vla_p2",
    init_checkpoint: str = "",
    seed: int = 42,
    save_freq: int = 0,
    wandb_enable: bool = True,
    wandb_project: str = "vla-jetson-vp",
):
    if mode == "prepare":
        res = prepare_vp_assets.remote(base_model=base_model)
        print("PREPARE_DONE:", json.dumps(res, indent=2))
    elif mode == "smoke":
        res = train_vp_full_ft.remote(
            run_name=run_name or "vp-smoke-20",
            steps=20,
            save_freq=20,
            batch_size=batch_size,
            lr=lr,
            warmup_steps=5,
            decay_lr=lr * 0.1,
            freeze_vision_encoder=False,
            color_jitter=False,
            ood_dr=ood_dr,
            ood_dr_mode=ood_dr_mode,
            base_model=base_model,
            dataset_name=dataset_name,
            init_checkpoint=init_checkpoint,
            seed=seed,
            wandb_enable=wandb_enable,
            wandb_project=wandb_project,
        )
        print("SMOKE_DONE:", json.dumps(res, indent=2))
    elif mode == "pilot":
        name = run_name or f"vp-pilot-s{steps}"
        eff_save_freq = save_freq if save_freq > 0 else (1000 if steps >= 2000 else max(steps // 2, 1))
        res = train_vp_full_ft.remote(
            run_name=name,
            steps=steps,
            save_freq=eff_save_freq,
            batch_size=batch_size,
            lr=lr,
            warmup_steps=warmup_steps,
            decay_lr=decay_lr,
            freeze_vision_encoder=False,
            color_jitter=color_jitter,
            ood_dr=ood_dr,
            ood_dr_mode=ood_dr_mode,
            base_model=base_model,
            dataset_name=dataset_name,
            init_checkpoint=init_checkpoint,
            seed=seed,
            wandb_enable=wandb_enable,
            wandb_project=wandb_project,
        )
        print("PILOT_DONE:", json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'prepare', 'smoke', or 'pilot'")
