"""The one results figure, plus the table view that backs it.

Encoding: hue carries the system, line style carries the serial condition.
That keeps identity readable in grayscale print and under color vision
deficiency, and it means only two hues are ever on the page.

Palette slots 1 and 2 from the reference categorical theme, validated
all-pairs in light mode (CVD delta E 24.7, normal-vision 33.6, both above
the floors).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

SYSTEM_COLOR = {"longctx": "#2a78d6", "mem0": "#eb6834"}
SERIAL_STYLE = {"preserved": "-", "stripped": "--", "skewed": ":"}
SYSTEM_LABEL = {"longctx": "Long context", "mem0": "Mem0"}
SERIAL_LABEL = {"preserved": "serials preserved", "stripped": "serials stripped", "skewed": "skewed clocks"}

INK = "#1a1a19"
MUTED = "#6b6a63"
GRID = "#e4e3dd"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary.json")
    ap.add_argument("--out", default="results/gaps.png")
    ap.add_argument("--dataset", default=None, help="restrict to one dataset")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(args.summary) as f:
        cells = json.load(f)["cells"]
    if args.dataset:
        cells = [c for c in cells if c["dataset"] == args.dataset]
    if not cells:
        raise SystemExit("no cells to plot")

    datasets = sorted(set(c["dataset"] for c in cells))
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(5.2 * len(datasets), 4.2), sharey=True, squeeze=False
    )

    for ax, ds in zip(axes[0], datasets):
        series = defaultdict(list)
        for c in cells:
            if c["dataset"] != ds:
                continue
            series[(c["system"], c["serial_mode"])].append(c)

        endpoints = []
        for (sysname, mode), rows in sorted(series.items()):
            rows.sort(key=lambda r: r["concurrent_frac"])
            x = [r["concurrent_frac"] for r in rows]
            y = [100 * r["accuracy"] for r in rows]
            lo = [100 * r["ci_low"] for r in rows]
            hi = [100 * r["ci_high"] for r in rows]
            color = SYSTEM_COLOR.get(sysname, "#1baf7a")

            ax.fill_between(x, lo, hi, color=color, alpha=0.14, linewidth=0)
            ax.plot(
                x, y,
                color=color,
                linestyle=SERIAL_STYLE.get(mode, "-"),
                linewidth=2,
                marker="o",
                markersize=5,
                markeredgecolor="#fcfcfb",
                markeredgewidth=1,
                label=f"{SYSTEM_LABEL.get(sysname, sysname)}, {SERIAL_LABEL.get(mode, mode)}",
            )
            if x:
                endpoints.append([x[-1], y[-1], f"{y[-1]:.0f}"])

        # Push overlapping end labels apart so close series stay readable.
        endpoints.sort(key=lambda e: e[1])
        for i in range(1, len(endpoints)):
            if endpoints[i][1] - endpoints[i - 1][1] < 4.0:
                endpoints[i][1] = endpoints[i - 1][1] + 4.0
        for ex, ey, label in endpoints:
            ax.annotate(label, xy=(ex, ey), xytext=(7, 0), textcoords="offset points",
                        color=MUTED, fontsize=9, va="center")

        ax.axhline(50, color=MUTED, linewidth=1, linestyle=(0, (2, 3)))
        ax.annotate(
            "blind choice between two facts",
            xy=(0.02, 50), xytext=(0, -13), textcoords="offset points",
            color=MUTED, fontsize=8,
        )
        ax.set_xlabel("Fraction of fact pairs written concurrently", color=INK, fontsize=10)
        ax.set_title(ds, color=INK, fontsize=11, loc="left")
        ax.set_ylim(0, 100)
        ax.set_xlim(-0.03, 1.12)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)

    axes[0][0].set_ylabel("Accuracy (%)", color=INK, fontsize=10)
    # handlelength matters: at the default the solid and dashed handles are too
    # short to tell apart, and line style is carrying the condition here.
    axes[0][0].legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK,
                      handlelength=4.0, borderpad=0.2, labelspacing=0.7)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="#fcfcfb")
    print(f"wrote {args.out}")

    table = args.out.rsplit(".", 1)[0] + "_table.csv"
    with open(table, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cells[0].keys()))
        w.writeheader()
        w.writerows(cells)
    print(f"wrote {table}")


if __name__ == "__main__":
    main()
