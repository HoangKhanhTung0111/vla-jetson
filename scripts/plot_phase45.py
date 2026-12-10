"""Plot the five-dimensional Pareto comparison for each disjoint split."""

import argparse
import json
from pathlib import Path

from scripts.plot_phase4 import plt, save_svg


METRICS = (("archive_bytes", "Archive\nMB", 1e6), ("mean_ms", "Policy latency\nms", 1),
           ("cuda_allocated_bytes", "Peak allocated\nGiB", 2**30), ("demo_rmse", "Demo RMSE", 1),
           ("drift_mae", "FP16 drift MAE", 1))
COLORS = {"fp16": "#303840", "weighted-target10": "#147e76", "vanilla-target10": "#bc5a21",
          "weighted-hardware": "#276197", "vanilla-hardware": "#a44772", "sequential": "#7153a4"}


def panel(ax, report, title):
    rows = [report["reference"], *(row for row in report["runs"] if not row["variant"].startswith("fp16-"))]
    xs = list(range(len(METRICS)))
    columns = [[row[key] / scale for row in rows] for key, _, scale in METRICS]
    limits = [(min(values), max(values)) for values in columns]
    for x, (low, high) in enumerate(limits):
        ax.vlines(x, 0, 1, color="#c5c9ce", lw=1, zorder=1)
        ax.text(x, 1.05, f"{high:.2f}", ha="center", fontsize=8.5)
        ax.text(x, -0.05, f"{low:.2f}", ha="center", va="top", fontsize=8.5)
    handles = {}
    for row, values in zip(rows, zip(*columns, strict=True), strict=True):
        name = row["variant"]
        y = [(v - lo) / (hi - lo) if hi > lo else 0.5 for v, (lo, hi) in zip(values, limits, strict=True)]
        width = 2 if name in report["pareto"] else 0.8
        plotted, = ax.plot(xs, y, label=name, color=COLORS[name], linewidth=width,
                           linestyle="-" if row["passes_quality"] else "--", marker="o", markersize=4)
        handles[name] = plotted
    ax.set(xticks=xs, xticklabels=[label for _, label, _ in METRICS], yticks=[], title=title, ylim=(-0.15, 1.14))
    ax.margins(x=0.09)
    ax.tick_params(axis="x", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return handles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({"svg.hashsalt": "smolvla-phase45", "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, figsize=(9.1, 6.8), layout="constrained")
    fig.suptitle("Jetson archive, latency, memory and action quality\n"
                 "Lower is better on each axis · Dashed lines exceed an offline quality limit")
    handles = {}
    for axis, name, title in zip(axes, ("validation", "heldout"), ("Validation", "Held-out evaluation"), strict=True):
        comparison = json.loads((args.runs / name / "comparison.json").read_text(encoding="utf-8"))
        handles.update(panel(axis, comparison, title))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    save_svg(fig, args.output)


if __name__ == "__main__":
    main()
