"""Prepare pinned SmolVLA assets from a verified cached checkpoint and public files."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

MODEL_REPO = "lerobot/smolvla_base"
MODEL_REVISION = "d9f33c94a60fb382c90dea2164c96845bd955e28"
MODEL_SHA256 = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
BACKBONE_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BACKBONE_REVISION = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"
DATASET_REPO = "lerobot/svla_so100_pickplace"
DATASET_REVISION = "87169e502b742f989b96c952bff7af55e248d467"
EPISODES = (0, 1, 2)
CAMERAS = {"top": "observation.images.camera1", "wrist": "observation.images.camera2"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_files(episode: int) -> tuple[str, dict[str, str]]:
    basename = f"episode_{episode:06d}"
    return f"data/chunk-000/{basename}.parquet", {
        camera: f"videos/chunk-000/observation.images.{camera}/{basename}.mp4" for camera in CAMERAS
    }


def manifest() -> dict:
    return {
        "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION, "weights_sha256": MODEL_SHA256},
        "backbone": {"repo": BACKBONE_REPO, "revision": BACKBONE_REVISION},
        "dataset": {"repo": DATASET_REPO, "revision": DATASET_REVISION, "episodes": list(EPISODES)},
    }


def download(url: str, path: Path, limit: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and 0 < path.stat().st_size <= limit:
        return
    print(f"Fetching {path.name}", flush=True)
    with urlopen(url, timeout=45) as response:
        payload = response.read(limit + 1)
    if not 0 < len(payload) <= limit:
        raise ValueError(f"Unexpected size for {url}: {len(payload)} bytes")
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(payload)
    temporary.replace(path)


def prepare(root: Path, cached_weights: Path) -> None:
    root = root.resolve()
    receipt = root / "assets.json"
    if receipt.exists() and json.loads(receipt.read_text(encoding="utf-8")) != manifest():
        raise ValueError("Existing asset manifest has different revisions. Use a new directory.")
    cached_weights = cached_weights.resolve(strict=True)
    if sha256(cached_weights) != MODEL_SHA256:
        raise ValueError("Cached weights do not match the pinned model SHA-256")

    model = root / "model"
    model.mkdir(parents=True, exist_ok=True)
    weights = model / "model.safetensors"
    if not weights.is_symlink() and not weights.exists():
        weights.symlink_to(cached_weights)
    if not weights.samefile(cached_weights):
        raise ValueError("The asset directory already points to a different checkpoint")

    model_base = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}"
    for name in (
        "config.json", "policy_preprocessor.json", "policy_postprocessor.json",
        "policy_preprocessor_step_5_normalizer_processor.safetensors",
        "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    ):
        download(f"{model_base}/{name}", model / name, limit=100_000)

    backbone_base = f"https://huggingface.co/{BACKBONE_REPO}/resolve/{BACKBONE_REVISION}"
    for name in (
        "config.json", "preprocessor_config.json", "processor_config.json", "tokenizer_config.json",
        "special_tokens_map.json", "tokenizer.json", "added_tokens.json", "chat_template.json",
    ):
        download(f"{backbone_base}/{name}", root / "backbone" / name, limit=10_000_000)

    dataset_base = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}"
    files = ["meta/info.json", "meta/tasks.jsonl"]
    for episode in EPISODES:
        table, videos = dataset_files(episode)
        files.extend((table, *videos.values()))
    for name in files:
        download(f"{dataset_base}/{name}", root / "dataset" / name, limit=10_000_000)
    receipt.write_text(json.dumps(manifest(), indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cached-weights", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.assets, args.cached_weights)


if __name__ == "__main__":
    main()
