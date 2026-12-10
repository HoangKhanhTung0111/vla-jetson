"""Make a one-layer follow-up bundle from the existing checkpoint-only ranking."""

import argparse
import json
from pathlib import Path
import shutil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spectra = json.loads((args.bundle / "spectra.json").read_text(encoding="utf-8"))
    best = min(spectra["plans"]["selective-8"],
               key=lambda name: (spectra["layers"][name]["budgets"]["90"]["relative_frobenius"], name))
    filename = spectra["layers"][best]["factor_file"]
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.bundle / filename, args.output / filename)
    spectra["plans"] = {"selective-1": {best: spectra["plans"]["selective-8"][best]}}
    (args.output / "spectra.json").write_text(json.dumps(spectra, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
