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
REFINEMENT_EPISODES = (10, 20, 30, 40)
CAMERAS = {"top": "observation.images.camera1", "wrist": "observation.images.camera2"}

# LFS SHA-256 values from the pinned dataset revision, in parquet/top/wrist order.
REFINEMENT_HASHES = {
    10: ("f00b9837f0e8e5dbf07bd1ac5fcb0448bf480c4ea588419564cc49f718d9aefd",
         "f47de1e3458f6afb4e0d4eac99b9bfc7fbdb6479f6805cbcbdff352408d56a7b",
         "21a78d8b6053018b5207974d88c021ff8d768736ceed37d1273e3fdbaa27725c"),
    20: ("ff576015b5111154b6822b005d2c554d6adca6a85898e3af4b2b5a617c945ce8",
         "2023027bd1f87b5360e48b7692dae7d8aac41a3fcca6bfa1c9a8d691a394f59e",
         "975134f17d8d5471a42f17e9ba2bda4d2adec60422f8bbcc36ac8d14f53f3210"),
    30: ("3cc765fd00b3d32b234f163202fdf339ff069c46536ab8ea516025bb9cffd265",
         "6ed11d44707501bd4cabf1ab02640f955db12f5fa98b021f68d66c5c0af9adb0",
         "adb85e1d887e2e18230cd061356cadd79066a9bb11c2a027c35f8656754ca8b8"),
    40: ("62efd4bc4218b0e955164fd09d9454b057ec2c3f694475f6805a841ed4dcfedd",
         "64cf971921a26ebd19518a7c5e6538b8b12e6b17233fa2a1966456430d267d01",
         "3e2732f6f21033c10e340b7df0f2a2768e8f5075d2963d054c81832fd1495309"),
}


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


def refinement_files() -> dict[str, str]:
    files = {}
    for episode in REFINEMENT_EPISODES:
        table, videos = dataset_files(episode)
        files.update(zip((table, *videos.values()), REFINEMENT_HASHES[episode], strict=True))
    return files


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


def prepare(root: Path, cached_weights: Path, refinement: bool = False) -> None:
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
    if refinement:
        for name, expected in refinement_files().items():
            target = root / "dataset" / name
            download(f"{dataset_base}/{name}", target, limit=10_000_000)
            if sha256(target) != expected:
                raise ValueError(f"Dataset file does not match pinned SHA-256: {name}")
    receipt.write_text(json.dumps(manifest(), indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--cached-weights", type=Path, required=True)
    parser.add_argument("--refinement", action="store_true", help="stage the Phase 2.5 evaluation episodes")
    args = parser.parse_args()
    prepare(args.assets, args.cached_weights, args.refinement)


if __name__ == "__main__":
    main()
