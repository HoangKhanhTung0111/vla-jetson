"""Prepare pinned LIBERO mesh assets inside the isolated Linux simulator environment."""

import argparse
import importlib.util
import json
import os
from pathlib import Path


ASSET_REPO = "lerobot/libero-assets"
ASSET_REVISION = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
ASSET_FILES = 586


def main():
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Local directory for the LIBERO assets snapshot")
    parser.add_argument("--config", type=Path, required=True, help="Directory for LIBERO_CONFIG_PATH")
    args = parser.parse_args()
    package = importlib.util.find_spec("libero")
    if package is None or not package.submodule_search_locations:
        raise RuntimeError("Install the pinned hf-libero package in the simulator environment")
    library = Path(next(iter(package.submodule_search_locations))) / "libero"
    snapshot = Path(snapshot_download(repo_id=ASSET_REPO, repo_type="dataset", revision=ASSET_REVISION,
                                      local_dir=args.assets.resolve(), max_workers=12))
    count = sum(path.is_file() and ".cache" not in path.relative_to(snapshot).parts for path in snapshot.rglob("*"))
    if count != ASSET_FILES:
        raise ValueError(f"Expected {ASSET_FILES} files in the pinned LIBERO asset tree, found {count}")
    assets = library / "assets"
    if assets.exists() and assets.resolve() != snapshot.resolve():
        raise ValueError("LIBERO already uses a different asset tree in this environment")
    if not assets.exists():
        assets.symlink_to(snapshot, target_is_directory=True)
    config = {"benchmark_root": library, "bddl_files": library / "bddl_files",
              "init_states": library / "init_files", "datasets": args.config.resolve() / "datasets", "assets": assets}
    args.config.mkdir(parents=True, exist_ok=True)
    # JSON is a YAML subset and avoids importing LIBERO's interactive first-run initializer.
    (args.config / "config.yaml").write_text(json.dumps({key: os.fspath(path) for key, path in config.items()},
                                                      indent=2) + "\n", encoding="utf-8")
    receipt = {"repo": ASSET_REPO, "revision": ASSET_REVISION, "files": count}
    (args.config / "sim-assets.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
