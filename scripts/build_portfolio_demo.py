"""Build an allowlisted, static replay site from published run evidence."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile

from vla_jetson.monitor_metrics import hardware


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/data/phase8"
PAGES_FILES = ("index.html", "replay.css", "replay.js", "rollout-poster.jpg", "architecture.svg")
MEDIA = ("phase8-libero.mp4", "phase8-demo.mp4", "phase5-libero-jetson.gif", "phase65-pareto.svg")
BENCHMARKS = ("torch", "trt-fp16", "trt-graph-five", "selective-graph-five")


def read_csv(name):
    with (EVIDENCE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def trace():
    summary = json.loads((EVIDENCE / "rollout-summary.json").read_text(encoding="utf-8"))
    ram_total = None
    board = []
    for sample in read_csv("rollout-tegrastats.csv"):
        fields = hardware(sample["raw"])
        ram_total = int(sample["ram_total_mib"])
        board.append({"ms": float(sample["elapsed_ms"]), "cpu": fields["cpu_pct"], "gpu": fields["gpu_pct"],
                      "ram": int(sample["ram_used_mib"]), "power": int(sample["vdd_in_mw"]) / 1000,
                      "temperature": float(sample["gpu_temperature_c"])})
    steps = []
    elapsed_ms = 0.0
    for sample in read_csv("rollout-steps.csv"):
        elapsed_ms += float(sample["loop_ms"])
        row = {"ms": round(elapsed_ms, 3)}
        if sample["inference_ms"]:
            row |= {"model": float(sample["inference_ms"]), "rtt": float(sample["rtt_ms"])}
        steps.append(row)
    if len(steps) != summary["steps"] or len(board) != summary["board_samples"]:
        raise ValueError("The rollout metadata and sample counts disagree")
    return {"summary": {key: summary[key] for key in ("instruction", "success", "steps", "wall_seconds", "trial_limit",
                                                        "seed", "init_state", "actions_per_chunk", "model_ms", "client_rtt_ms")}
            | {"fps": summary["simulator"]["control_hz"], "ram_mib": ram_total,
               "board_duration_ms": summary["policy"]["duration_ms"]}, "board": board, "steps": steps}


def performance():
    source = json.loads((ROOT / "docs/data/phase65-final.json").read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in source["rows"]}
    columns = ("label", "latency_ms", "gpu_active_bytes", "energy_j_per_chunk", "task_successes", "task_episodes")
    return [{"id": key, **{column: rows[key][column] for column in columns}} for key in BENCHMARKS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    site = args.output
    site.mkdir(parents=True, exist_ok=False)
    assets = site / "assets"
    assets.mkdir()
    for filename in PAGES_FILES:
        target = site if filename.endswith((".html", ".css", ".js")) else assets
        copyfile(ROOT / "portfolio" / filename, target / filename)
    for filename in MEDIA:
        copyfile(ROOT / "docs/media" / filename, assets / filename)
    copyfile(ROOT / "vla_jetson/dashboard_web/style.css", site / "dashboard.css")
    (site / ".nojekyll").touch()
    (site / "replay.json").write_text(json.dumps(trace() | {"benchmarks": performance()}, allow_nan=False,
                                                separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
