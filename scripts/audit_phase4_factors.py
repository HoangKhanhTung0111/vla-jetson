"""Independently reconcile FP16 factor files with the theoretical SVD residual."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch

from vla_jetson.smolvla_assets import sha256


@torch.inference_mode()
def audit(bundle: Path, checkpoint: Path) -> dict:
    torch.set_num_threads(4)
    source = bundle / "spectra.json"
    spectra = json.loads(source.read_text(encoding="utf-8"))
    if sha256(checkpoint) != spectra["weight_sha256"]:
        raise ValueError("The checkpoint no longer matches the factor bundle")
    sampled = []
    for component in ("vision", "language", "expert"):
        options = sorted((name, row) for name, row in spectra["layers"].items()
                         if row["component"] == component and "factor_file" in row)
        sampled.extend((options[0], options[-1]))
    records = []
    with safe_open(checkpoint, framework="pt") as checkpoint_data:
        for name, layer in sampled:
            path = bundle / layer["factor_file"]
            if sha256(path) != layer["factor_sha256"]:
                raise ValueError(f"Unexpected factor file for {name}")
            cache = torch.load(path, weights_only=True, map_location="cpu")
            dense = checkpoint_data.get_tensor(name + ".weight").half().float()
            for budget, row in layer["budgets"].items():
                rank = row["rank"]
                restored = cache["up"][:, :rank].float() @ cache["down"][:rank].float()
                residual = ((dense - restored).norm() / dense.norm()).item()
                error = abs(residual - row["relative_frobenius"])
                if error > 0.001:
                    raise ValueError(f"Factor residual did not match the expected error for {name}, rank {rank}")
                records.append({"layer": name, "component": layer["component"], "relative_budget": int(budget),
                                "rank": rank, "measured_relative_frobenius": residual,
                                "theoretical_relative_frobenius": row["relative_frobenius"], "abs_difference": error})
    return {"spectra_sha256": sha256(source), "checkpoint_sha256": spectra["weight_sha256"], "checks": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.bundle, args.checkpoint), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
