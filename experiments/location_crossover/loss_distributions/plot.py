"""Plot the exact empirical exceedance curves for the two headline recordings."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
LINES = (
    ("equal_frequency", "Equal-frequency GPS", "#005D62", "-", "s"),
    ("learned", "Learned GPS", "#9D482D", "-", "o"),
    ("fixed", "Fixed radio pair", "#161616", (0, (4, 2)), None),
    ("selected_radio", "Selected radio tracker", "#353535", (0, (1, 1.5)), None),
)


def plot(curve_csv, output):
    with curve_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.55, "path.simplify": False})
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(4.76, 3.65))
    fig.subplots_adjust(left=0.12, right=0.982, bottom=0.215, top=0.941,
                        wspace=0.17, hspace=0.37)
    limit = 10
    panels = ((2, 1, "a"), (34, 1, "b"), (2, 2, "c"), (34, 2, "d"))
    for ax, (scenario, gps_probes, letter) in zip(axes.flat, panels):
        for policy, label, color, style, marker in LINES:
            if gps_probes == 2 and policy in {"equal_frequency", "learned"}:
                policy = "guided_" + policy
            subset = [r for r in rows if int(r["scenario"]) == scenario and r["policy"] == policy]
            x = np.array([float(r["threshold_db"]) for r in subset])
            n = int(subset[0]["sweeps"])
            y = np.array([100 * int(r["exceedances"]) / n for r in subset])
            if x[0] != 0 or x[-1] > limit or y[-1] != 0:
                raise ValueError(f"Plot would truncate the {policy} distribution in Scenario {scenario}")
            # Extend the observed zero exceedance through the common displayed range.
            x = np.r_[x, limit]
            y = np.r_[y, y[-1]]
            ax.step(x, y, where="post", color=color, linestyle=style, linewidth=1.02,
                    label=label, marker=marker, markerfacecolor="white" if marker == "s" else color,
                    markevery=np.flatnonzero(np.isin(x, [1, 3, 6])).tolist(), markersize=3.3,
                    markeredgewidth=0.7, clip_on=False)
        for reference in (1, 3, 6):
            ax.axvline(reference, color="0.80", linewidth=0.5, zorder=0)
        title = "one GPS probe" if gps_probes == 1 else "two GPS probes"
        ax.set_title(f"({letter}) Scenario {scenario}, {title}", loc="left",
                     fontweight="bold", fontsize=9.4, pad=3)
        ax.set(xlim=(0, limit), xticks=(0, 1, 3, 6, 8, 10), ylim=(0, 101), yticks=(0, 25, 50, 75, 100))
        ax.tick_params(direction="out", length=2.2, width=0.55, pad=2)
        ax.grid(axis="y", color="0.91", linewidth=0.4)
        ax.set_axisbelow(True)
    fig.text(0.024, 0.577, "Sweeps exceeding threshold (%)", rotation=90,
             ha="center", va="center")
    fig.text(0.55, 0.118, "Measured loss threshold (dB)", ha="center", va="center")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.012), ncol=2,
               frameon=False, handlelength=2.0, handletextpad=0.5, columnspacing=1.25,
               labelspacing=0.18, borderaxespad=0, fontsize=8.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "Measured receive-beam loss in Scenarios 2 and 34",
                                  "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "results/exceedance.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.output)
