"""Render the stateless guided-pair estimates, including cells with full-range uncertainty."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .menu import METHODS, SCENARIOS
from .report import read


def draw(output):
    rows = read("round4_inference/results/endpoint_intervals.csv")
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "font.size": 8.4, "axes.linewidth": .6})
    fig, axes = plt.subplots(1, 2, figsize=(4.78, 2.8), sharey=True)
    styles = (("#005d62", "s", "Quantile segments"),
              ("#9d482d", "o", "Coverage-optimized segments"))
    panels = (("pp", 8, (-45, 32), "(a) Miss rate", "Difference (percentage points)"),
              ("db", 1, (-2.15, 1.17), "(b) Mean loss", "Difference (dB)"))
    groups = {}
    for ax, (unit, adjust, limits, title, xlabel) in zip(axes, panels, strict=True):
        for i, scenario in enumerate(SCENARIOS):
            y = len(SCENARIOS) - i
            for j, (encoder, (color, marker, _)) in enumerate(zip(METHODS, styles, strict=True)):
                row, = (r for r in rows if int(r["scenario"]) == scenario
                        and r["unit"] == unit and int(r["adjustment"]) == adjust
                        and r["family"] == "all_raw_pair_selected"
                        and r["contrast"] == f"guided_{encoder}-selected_radio")
                groups[scenario] = int(row["passes"])
                point, low, high = (float(row[k]) for k in ("estimate", "low", "high"))
                yy = y + (.13 if j == 0 else -.13)
                if np.isfinite(float(row["critical"])):
                    if low < limits[0] or high > limits[1]:
                        raise ValueError("Plot limits would hide a finite interval")
                    ax.hlines(yy, low, high, color=color, lw=.85)
                elif j == 0:
                    ax.axhspan(y - .44, y + .44, facecolor=".94", zorder=-2)
                    ax.text(.975, y, "full range", ha="right", va="center", fontsize=7.4,
                            color=".35", transform=ax.get_yaxis_transform())
                ax.plot(point, yy, marker=marker, mfc="white" if j == 0 else color,
                        mec=color, mew=.85, ms=3.6, zorder=3)
        ax.set_xlim(*limits)
        ax.set_ylim(.45, 8.55)
        ax.axvline(0, color=".37", ls=":", lw=.75, zorder=-1)
        ax.axhline(1.5, color=".67", lw=.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.1, width=.55, length=2)
        ax.set_title(title, fontsize=9.2, loc="left", pad=4)
        ax.set_xlabel(xlabel, labelpad=3)
    axes[0].set_yticks(range(8, 0, -1), [f"{s} ({groups[s]})" for s in SCENARIOS])
    axes[0].set_ylabel("Scenario (passes)", labelpad=2)
    axes[0].set_xticks([-40, -20, 0, 20])
    axes[1].set_xticks([-2, -1, 0, 1])
    handles = [Line2D([], [], color=c, marker=m, label=t, lw=.85, ms=3.8,
                      mfc="white" if j == 0 else c)
               for j, (c, m, t) in enumerate(styles)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, 1.0), ncol=2,
               frameon=False, fontsize=8.5, handlelength=1.6, columnspacing=1)
    fig.subplots_adjust(left=.15, right=.99, top=.82, bottom=.16, wspace=.16)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
