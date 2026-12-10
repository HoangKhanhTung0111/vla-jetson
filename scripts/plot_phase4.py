"""Build standalone vector plots from the measured comparison, using local Matplotlib."""

import argparse
from io import StringIO
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BLUE = "#184f78"
ORANGE = "#b14819"
TEAL = "#19766e"


def save_svg(fig, path):
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    lines = (line.rstrip() for line in svg.getvalue().splitlines())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    plt.close(fig)


def rank_plot(data, output):
    by_label = {row["variant"]: row for row in data["cases"]}
    budgets = [ratio for ratio in (25, 50, 75, 90) if f"rank-{ratio}" in by_label]
    rows = [by_label[f"rank-{ratio}"] for ratio in budgets]
    fig, ax = plt.subplots(figsize=(7.4, 5.0), layout="constrained")
    ax.plot(budgets, [row["demo_rmse"] for row in rows], "o-", color=BLUE, label="Demonstration RMSE")
    ax.plot(budgets, [row["drift_mae"] for row in rows], "s-", color=ORANGE, label="Paired drift MAE")
    baseline = data["reference"]["demo_rmse"]
    ax.axhline(baseline, color=BLUE, linestyle=":", label="FP16 demonstration RMSE")
    ax.axhline(data["quality_limits"]["maximum_drift_mae"], color=ORANGE, linestyle=":",
               label="Drift limit")
    ax.set(title="Rank sensitivity across all 120 MLP layers",
           xlabel="Rank budget (% of parameter break-even rank)", ylabel="Error in recorded action units",
           xticks=budgets, ylim=(0, None))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, frameon=False, fontsize=9)
    save_svg(fig, output / "phase4-rank-quality.svg")


def pareto_plot(data, output):
    control = data["reference"]
    rows = {row["variant"]: row for row in data["cases"]
            if row["variant"] not in ("fp16-start", "fp16-end", "selective-8-reload")}
    rows["fp16"] = control

    def point(row):
        return 100 * (1 - row["archive_bytes"] / control["archive_bytes"]), row["policy_mean_ms"]

    fig, ax = plt.subplots(figsize=(8.1, 5.1), layout="constrained")
    for flag, label, color in ((False, "Exceeds quality limits", ORANGE), (True, "Within quality limits", TEAL)):
        subgroup = [row for row in rows.values() if row["passes_quality_limits"] == flag]
        if subgroup:
            x, y = zip(*(point(row) for row in subgroup))
            ax.scatter(x, y, facecolors=color if flag else "none", edgecolors=color, s=47, label=label, zorder=3)
    for key, label, color, style in (("pareto_unconstrained", "Size/latency frontier", ORANGE, "--"),
                                     ("pareto_quality_filtered", "Quality-filtered frontier", TEAL, "-")):
        x, y = zip(*(point(rows[name]) for name in data[key]))
        ax.plot(x, y, color=color, linestyle=style, linewidth=1.2, label=label, zorder=2)
    offsets = {"fp16": (7, 9), "energy-95": (6, -18), "selective-8": (-8, -3), "selective-1": (-8, 7),
               "vision-75": (8, -7), "expert-75": (6, 4), "language-75": (6, 8), "rank-50": (6, 8)}
    for name, row in rows.items():
        x, y = offsets.get(name, (6, 4))
        ax.annotate("FP16" if name == "fp16" else name, point(row), textcoords="offset points",
                    xytext=(x, y), ha="right" if x < 0 else "left", fontsize=8)
    ax.set(title="Measured storage–latency trade-off on Jetson Orin NX",
           xlabel="Archive size reduction vs FP16 (%)", ylabel="Mean policy latency (ms per chunk)")
    ax.margins(x=0.14, y=0.13)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=False, fontsize=8)
    save_svg(fig, output / "phase4-compression-latency.svg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.comparison.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"svg.hashsalt": "smolvla-phase4", "font.family": "DejaVu Sans"})
    rank_plot(data, args.output)
    pareto_plot(data, args.output)


if __name__ == "__main__":
    main()
