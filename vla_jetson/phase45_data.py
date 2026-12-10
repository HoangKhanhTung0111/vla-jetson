"""Pinned, disjoint SO-100 episodes for Phase 4.5."""

import argparse
from pathlib import Path

from .smolvla_assets import (ACTIVATION_EPISODES, ACTIVATION_HASHES, DATASET_REPO, DATASET_REVISION,
                             EPISODES, REFINEMENT_EPISODES, download, hashed_episode_files, sha256)
from .smolvla_dataset import REFERENCE_EPISODES


HASHES = {
    "calibration": ACTIVATION_HASHES,
    "validation": {
        12: ("4bd1f377ca141b51f825a3939fcf6d2a3a05d5667568dfde49f3e5c0e13b2283",
             "6ff3de20049a5932416dbcbcfd2ce2fd249d98bb3731f1c4349c2f3179f4d363",
             "2a92fb04f74417ea7e5d47ae9d20f79146b6a95a5dbd0f340ce6cb1ce2e451a3"),
        22: ("9bf45417ad5b414d65efc8df180d295be260454b2b5cfcbd584bda7ec9d6efce",
             "112d646ffd338b7889fcc81d9926e5bc86a1d5d2445fb9ac814cf6feb3bd9d41",
             "cec57576a15db1efe46063827056312e9168b81cb0e3acafea843b06e365be50"),
        32: ("31e7fbd1afb11f61b5b14cee71b1b92121101ddbaeeefb0322b8a6574d9da430",
             "13584978d01da9b9304f64a13c0fdaad4bfa29b39e1089053079ad9bbe16ab6e",
             "aef1aca9c0c2df64543ed0f7cf322230154e44b88ec14b944daf4e2a02e90b7c"),
        42: ("a963e5c62c40512e935f7a78cc573b625f3ac3ca21e19a201d3bb8ae0a62eb95",
             "53f1b43843836fd8bfce1d8ec16507f9d4893ac2d8c1a803b65768b538283b63",
             "a7e21c1578b0ddd00e17463d90d597fcacfc3fb74e0cc2be398b7b32f17b7cd0"),
    },
    "heldout": {
        18: ("a56deccd6fcfa5c1a7ca00c4303513402886a64a04e2ebda00d80ff2b7b5ea8f",
             "def95f7e55498c99314608c87a998b32263f3f754c982a54e2ccd9981bf1668a",
             "b3cfb6127efe3219fa00473efc3c3d092dba11a02bdab752ff55ae1312b19042"),
        28: ("ac64801db01d7b321d9e1096d3a9e6059ed051409156e499814827172aebf28a",
             "0e98ef8de373da1d1f79f8a6eae0f21233d192a6b88446650a6eacdccc7a5a65",
             "298169428d8cc810535d894e12b17b9a4bbaba70ff629a52dd198ede96ccfa0a"),
        38: ("c09185206fca13337f4e556cc1304bcfd134ec8967b7a31b1b03c9e35f561448",
             "692c1ee0ce00970be897893dd83028ff28a6b87a0b2ad9d52e820a3ae6e3e19c",
             "8f90afa5dffc1eb7e4af6d2075430ed542634df4d18267bc3cab95705a9e48f7"),
        48: ("5a61245d9a42f365c47fe94ebd55cf57316f7c7be12ad6a25a1a281a94bd11b9",
             "fd57dd974d35f2012c878840c15880d8210fbc9240b25250606bbc6a34c14607",
             "0635f84974555670a5767f055787393498dc972e928f13cb7210e04d07864fdf"),
    },
}


def splits() -> dict:
    groups = {"normalization": REFERENCE_EPISODES, "previous_evaluation": (*EPISODES, *REFINEMENT_EPISODES),
              **{name: tuple(episodes) for name, episodes in HASHES.items()}}
    combined = [episode for group in groups.values() for episode in group]
    if len(set(combined)) != len(combined) or groups["calibration"] != ACTIVATION_EPISODES:
        raise ValueError("Phase 4.5 episode splits overlap or calibration changed")
    return groups


def verify_split(dataset: Path, split: str, *, fetch: bool = False) -> dict:
    splits()
    files = hashed_episode_files(HASHES[split])
    root = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}"
    for name, expected in files.items():
        if fetch:
            download(f"{root}/{name}", dataset / name, limit=10_000_000)
        if sha256(dataset / name) != expected:
            raise ValueError(f"{split} data does not match the pinned SHA-256: {name}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=tuple(HASHES), required=True)
    args = parser.parse_args()
    files = verify_split(args.dataset, args.split, fetch=True)
    print(f"{args.split}: verified {len(files)} files, {sum((args.dataset / path).stat().st_size for path in files)} bytes")


if __name__ == "__main__":
    main()
