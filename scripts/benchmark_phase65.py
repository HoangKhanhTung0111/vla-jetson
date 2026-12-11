"""Run the reproducible Jetson LIBERO timing and memory matrix."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
import sqlite3
import subprocess
import sys

from scripts.audit_phase65_memory import audit
from vla_jetson.libero_assets import FILES, WEIGHTS_SHA


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    engine: str = ""
    steps: int = 10
    graph: bool = False
    static: bool = False

    @property
    def runtime(self):
        if self.graph:
            return f"{self.engine}-graph-expert"
        return self.engine or ("torch-static" if self.static else "torch")

    def flags(self, root):
        values = ["--denoising-steps", str(self.steps)]
        if self.engine:
            values.extend(("--engines", str(root / self.engine / "engines.json")))
        if self.graph:
            values.append("--cuda-graph-expert")
        if self.static:
            values.append("--static-flow")
        return values


VARIANTS = (
    Variant("torch", "PyTorch FP16"),
    Variant("torch-static", "PyTorch static FP16", static=True),
    Variant("trt-fp16", "TensorRT FP16", "trt-fp16"),
    Variant("trt-selective", "Selective W8A8", "trt-selective"),
    Variant("trt-maximum", "Maximum W8A8", "trt-maximum"),
    Variant("trt-graph", "FP16 + graph", "trt-fp16", graph=True),
    Variant("trt-five", "FP16 + five steps", "trt-fp16", steps=5),
    Variant("trt-graph-five", "FP16 + graph + five steps", "trt-fp16", steps=5, graph=True),
    Variant("selective-graph", "Selective W8A8 + graph", "trt-selective", graph=True),
    Variant("selective-five", "Selective W8A8 + five steps", "trt-selective", steps=5),
    Variant("selective-graph-five", "Selective W8A8 + graph + five steps", "trt-selective", steps=5, graph=True),
)
BY_KEY = {mode.key: mode for mode in VARIANTS}


def unique_bytes(paths):
    unique = {}
    for path in paths:
        stat = path.stat()
        unique.setdefault((stat.st_dev, stat.st_ino), stat.st_size)
    return sum(unique.values())


def storage(assets, phase6, variant):
    checkpoint = assets / "model/model.safetensors"
    support = [assets / "model" / name for name in FILES]
    support.extend(path for path in (assets / "backbone").iterdir() if path.is_file())
    engines = []
    manifest_paths = []
    if variant.engine:
        path = phase6 / variant.engine / "engines.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (manifest["weights_sha256"] != WEIGHTS_SHA or manifest["runtime"] != variant.engine
                or set(manifest["components"]) != {"vision", "prefix", "expert"}):
            raise ValueError("Engine manifest does not match the verified LIBERO components")
        engines = [path.parent / item["file"] for item in manifest["components"].values()]
        if any(file.stat().st_size != item["plan_bytes"]
               for file, item in zip(engines, manifest["components"].values(), strict=True)):
            raise ValueError("A serialized engine length differs from its manifest")
        manifest_paths.append(path)
    return {"checkpoint_bytes": checkpoint.stat().st_size, "engine_bytes": unique_bytes(engines),
            "deployable_bytes": unique_bytes([checkpoint, *support, *engines, *manifest_paths])}


def orders(modes, rounds):
    random = Random(65004)
    for iteration in range(rounds):
        values = list(modes)
        random.shuffle(values)
        if iteration == 0 and "torch" in values:
            values.remove("torch")
            values.insert(0, "torch")
        yield values


def execute(command, log, timeout):
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase6", type=Path, default=Path("artifacts/phase6"))
    parser.add_argument("--assets", type=Path, default=Path("artifacts/phase5/assets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, help="Defaults to three timing rounds or two memory rounds")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--power-mode", type=int, default=0)
    parser.add_argument("--variants", nargs="+", choices=BY_KEY, default=list(BY_KEY))
    parser.add_argument("--pass", dest="pass_type", choices=("timing", "memory"), required=True)
    args = parser.parse_args()
    rounds = args.rounds if args.rounds is not None else (3 if args.pass_type == "timing" else 2)
    if min(rounds, args.warmups) < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("Use positive round/warm-up counts and distinct variants")
    parent = args.output / args.pass_type
    parent.mkdir(parents=True, exist_ok=False)
    order = list(orders(args.variants, rounds))
    receipt = {"schedule_seed": 65004, "order": order, "power_mode_index": args.power_mode, "warmups": args.warmups,
               "storage": {key: storage(args.assets, args.phase6, BY_KEY[key]) for key in args.variants},
               "errors": {}}
    path = parent / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    control = args.output / "timing/round-0/torch/benchmark.json"
    for index, sequence in enumerate(order):
        folder = parent / f"round-{index}"
        folder.mkdir()
        for key in sequence:
            print(f"{args.pass_type} round {index}: {key}", flush=True)
            run = folder / key
            command = [sys.executable, "-s", "-m", "scripts.benchmark_phase6", "--inputs", str(args.phase6 / "inputs"),
                       "--assets", str(args.assets), "--output", str(run), "--warmups", str(args.warmups),
                       "--power-mode", str(args.power_mode), *BY_KEY[key].flags(args.phase6)]
            if key != "torch" and control.exists():
                command.extend(("--baseline", str(control)))
            try:
                if args.pass_type == "memory":
                    logfile = folder / f"{key}.log"
                    trace = folder / key
                    execute(["nsys", "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda,nvtx",
                             "--cuda-memory-usage=true", "--output", str(trace), *command, "--memory-stages"],
                            logfile, 300)
                    database = trace.with_suffix(".sqlite")
                    execute(["nsys", "export", "--type=sqlite", "--output", str(database),
                             str(trace.with_suffix(".nsys-rep"))], folder / f"{key}.export.log", 120)
                    (run / "cuda-allocation.json").write_text(json.dumps(audit(database), indent=2) + "\n",
                                                              encoding="utf-8")
                else:
                    execute(command, folder / f"{key}.log", 180)
            except (subprocess.SubprocessError, OSError, ValueError, sqlite3.Error) as exc:
                receipt["errors"][f"round-{index}/{key}"] = str(exc)
                path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if receipt["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
