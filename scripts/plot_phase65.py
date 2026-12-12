"""Render four measured LIBERO trade-off views from the audit JSON."""

import argparse
import json
from pathlib import Path

from scripts.analyze_phase65 import frontier, has_objectives


def place_labels(axis, labels):
    from matplotlib.font_manager import FontProperties
    from matplotlib.transforms import Bbox

    figure = axis.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    font = FontProperties(size=9, weight="bold")
    scale = figure.dpi / 72
    bound = axis.bbox
    locations = [axis.transData.transform((x, y)) for x, y, _, _ in labels]
    obstacles = [Bbox.from_bounds(x - 4, y - 4, 8, 8) for x, y in locations]
    offsets = [(r * dx, r * dy) for r in (9, 15, 23, 31, 40)
               for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))]
    for (X, Y, name, color), (px, py) in zip(labels, locations, strict=True):
        width, height, descent = renderer.get_text_width_height_descent(name, font, ismath=False)
        for dx, dy in offsets:
            cx, cy = px + dx * scale, py + dy * scale
            rect = Bbox.from_bounds(cx - width / 2 - 2, cy - (height + descent) / 2 - 2,
                                    width + 4, height + descent + 4)
            if (bound.contains(*rect.p0) and bound.contains(*rect.p1)
                    and not any(rect.overlaps(other) for other in obstacles)):
                obstacles.append(rect)
                break
        arrow = {"arrowstyle": "-", "color": color, "alpha": 0.55, "linewidth": 0.6} if max(abs(dx), abs(dy)) > 15 else None
        axis.annotate(name, (X, Y), xytext=(dx, dy), textcoords="offset points", color=color,
                      ha="center", va="center", fontproperties=font, arrowprops=arrow, zorder=4)


def charts(result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator

    matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "libero-pareto",
                                "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                                "axes.spines.right": False})
    reference = result["status"] == "phase6-reference"
    memory = result["memory_axis"]
    memory_label = "Sampled shared board RAM (GiB)" if reference else "Traced process CUDA memory (GiB)"
    memory_scale = 1024 if reference else 1024**3
    success_memory = "closed_loop_peak_board_ram_mib" if reference else memory
    latency_label = "Mean model latency (ms)" if reference else "Median round mean latency (ms)"
    rows = result["rows"]
    specs = [
        ("latency_ms", memory, "Runtime footprint", latency_label, memory_label, 1, memory_scale, True),
        ("latency_ms", "chunk_mae", "Action drift", latency_label, "Chunk MAE vs. PyTorch FP16", 1, 1, True),
        (success_memory, "task_failure_rate", "Closed-loop task success", memory_label,
         "Pilot success (% of 3 trials)" if reference else "Observed task success (%)",
         memory_scale, 1, False),
        ("latency_ms", "energy_j_per_chunk", "Board energy", latency_label, "Energy per chunk (J)", 1, 1, True),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(12.4, 8.4), facecolor="#f7f9fc")
    figure.subplots_adjust(left=0.09, right=0.96, bottom=0.21, top=0.86, hspace=0.55, wspace=0.26)
    title = "Phase 6 reference trade-offs" if reference else "Jetson LIBERO trade-offs"
    status = ("Historical physical runs  ·  separate CUDA allocations and combined variants pending" if reference
              else "Matched LIBERO observations  ·  measured configurations only")
    figure.text(0.09, 0.955, title, fontsize=21, weight="bold", color="#17283b")
    figure.text(0.09, 0.915, status, fontsize=10.5, color="#4b6075")
    for axis, (x, y, heading, x_label, y_label, sx, sy, log) in zip(axes.flat, specs, strict=True):
        markers = []
        available = [row for row in rows if has_objectives(row, (x, y))]
        efficient = {row["id"] for row in frontier([r for r in available if r["quality_pass"] is True], (x, y))}
        axis.set_title(heading, loc="left", weight="bold", color="#17283b")
        axis.set(xlabel=x_label, ylabel=y_label, facecolor="white")
        axis.grid(alpha=0.28, color="#91a3b5")
        if log and available:
            axis.set_xscale("log")
            ticks = [tick for tick in (100, 150, 200, 300, 500, 1000, 1500, 2000)
                     if min(row[x] for row in available) * 0.8 <= tick <= max(row[x] for row in available) * 1.25]
            axis.xaxis.set_major_locator(FixedLocator(ticks))
            axis.xaxis.set_major_formatter("{x:.0f}")
            axis.xaxis.set_minor_formatter(plt.NullFormatter())
        if y == "task_failure_rate":
            axis.set_ylim(-5, 110)
        if not available:
            axis.text(0.5, 0.5, "Measurements pending", transform=axis.transAxes, ha="center", color="#4b6075")
        if y == "chunk_mae":
            axis.axhline(0.04, color="#956845", linewidth=1, linestyle="--")
        for index, row in enumerate(rows, 1):
            if row not in available:
                continue
            X = row[x] / sx
            Y = (1 - row[y]) * 100 if y == "task_failure_rate" else row[y] / sy
            failed = row["quality_pass"] is False
            color = "#b13c36" if failed else "#057f86" if row["id"] in efficient else "#57728f"
            if y == "task_failure_rate" and not reference:
                low, high = row["task_success_wilson"]
                axis.errorbar(X, Y, yerr=[[max(0, Y - 100 * low)], [max(0, 100 * high - Y)]],
                              fmt="none", ecolor=color, alpha=0.45, capsize=3, zorder=2)
            axis.scatter(X, Y, marker="x" if failed else "o", c=color, s=54 if failed else 43, zorder=3)
            if not reference:
                markers.append((X, Y, str(index), color))
                continue
            shift = [(-9, 8), (8, -10), (7, 8), (13, -6), (6, 6), (-8, -12), (-10, 5)][(index - 1) % 7]
            axis.annotate(str(index), (X, Y), xytext=shift, textcoords="offset points", color=color,
                          fontsize=9, weight="bold", annotation_clip=False)
        if markers:
            place_labels(axis, markers)
    labels = [f"{index}  {row['label']}" for index, row in enumerate(rows, 1)]
    for start in range(0, len(labels), 4):
        figure.text(0.09, 0.115 - start * 0.006, "     ".join(labels[start:start + 4]), fontsize=9, color="#354d63")
    legend = [Line2D([], [], marker="o", linestyle="none", color="#057f86", label="Pairwise frontier"),
              Line2D([], [], marker="o", linestyle="none", color="#57728f", label="Other measured point"),
              Line2D([], [], marker="x", linestyle="none", color="#b13c36", label="Failed quality gate")]
    figure.legend(handles=legend, loc="lower right", bbox_to_anchor=(0.965, 0.018), frameon=False, ncol=3, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, metadata={"Date": None, "Creator": "vla-jetson"})
    plt.close(figure)
    if path.suffix.lower() == ".svg":
        svg = path.read_text(encoding="utf-8")
        path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    charts(json.loads(args.input.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
