"""Stage the separate LIBERO checkpoint and tokenizer by immutable revisions."""

import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path
from urllib.request import urlopen

from .smolvla_assets import download, sha256


MODEL = "HuggingFaceVLA/smolvla_libero"
REVISION = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Instruct"
BACKBONE_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
WEIGHTS_BYTES = 1_218_047_032
WEIGHTS_SHA = "71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f"
STATS_SHA = "7008ba73c73887e5a7e631d478de9563ec5a0c51b7f0327f2530d7326c4b039e"
FILES = {
    "config.json": "e346a63094732ea28e05b08302a218306cf6541960b663a3cb4b6948e4efe6e0",
    "policy_preprocessor.json": "29267ff4423fcce93bbd76ad0f386905f9de5d267ca13379a5795a514a81b7a9",
    "policy_postprocessor.json": "ad2d22405cb63be4932c4a4d9a69bc9953df02a01235c5f420b679dbe6bfe7c5",
    "policy_preprocessor_step_5_normalizer_processor.safetensors": STATS_SHA,
    "policy_postprocessor_step_1_unnormalizer_processor.safetensors": STATS_SHA,
}


def prepare(root: Path, *, weights: bool = False) -> None:
    model_url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
    backbone_url = f"https://huggingface.co/{BACKBONE}/resolve/{BACKBONE_REVISION}"
    for name, expected in FILES.items():
        path = root / "model" / name
        download(f"{model_url}/{name}", path, 100_000)
        if sha256(path) != expected:
            raise ValueError(f"LIBERO checkpoint metadata digest mismatch for {name}")
    for name in ("config.json", "added_tokens.json", "chat_template.json", "preprocessor_config.json",
                 "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
                 "vocab.json", "merges.txt"):
        download(f"{backbone_url}/{name}", root / "backbone" / name, 10_000_000)
    checkpoint = root / "model/model.safetensors"
    if weights and not checkpoint.exists():
        partial = checkpoint.with_suffix(".partial")
        checksum = digest()
        total = 0
        with urlopen(f"{model_url}/model.safetensors", timeout=90) as source, partial.open("wb") as target:
            for data in iter(lambda: source.read(4 << 20), b""):
                total += len(data)
                if total > WEIGHTS_BYTES:
                    raise ValueError("Unexpected LIBERO checkpoint length")
                checksum.update(data)
                target.write(data)
        if total != WEIGHTS_BYTES or checksum.hexdigest() != WEIGHTS_SHA:
            raise ValueError("Downloaded LIBERO checkpoint differs from its pinned revision")
        partial.replace(checkpoint)


def verify_model(root: Path) -> None:
    for name, expected in FILES.items():
        if sha256(root / "model" / name) != expected:
            raise ValueError(f"LIBERO checkpoint metadata digest mismatch for {name}")
    path = root / "model/model.safetensors"
    if path.stat().st_size != WEIGHTS_BYTES or sha256(path) != WEIGHTS_SHA:
        raise ValueError("Expected the pinned HuggingFaceVLA LIBERO weights")


def read_inputs(folder, split):
    """Verify the Phase 6 observation manifest without importing the ML runtime."""
    from .libero_wire import Observation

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
        actual = digest(payload).hexdigest()
        if actual != entry["sha256"] or actual in seen:
            raise ValueError("Input digest mismatch or duplicated observation")
        seen.add(actual)
        observation = Observation.decode(payload)
        if observation.step != entry["step"]:
            raise ValueError("Observation step does not match the case manifest")
        if entry["split"] == split:
            yield entry, observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--download-weights", action="store_true")
    args = parser.parse_args()
    prepare(args.assets, weights=args.download_weights)
    if args.download_weights:
        verify_model(args.assets)


if __name__ == "__main__":
    main()
