"""Plot recording-level two-bit effects against the share of flat sweeps."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
STYLES = {
    "equal_frequency": ("Quantile segments", "#005D62", "s", "white"),
    "learned": ("Coverage-optimized segments", "#9D482D", "o", "#9D482D"),
}
PANELS = (
    ("one_probe_minus_fixed_radio", "(a)  One-probe GPS minus RF-only fixed pair"),
    ("gps_guided_tracker_minus_matched_tracker", "(b)  GPS-guided tracker minus ordered-pair control"),
)
# Labels attach to the midpoint between encoders. Offsets keep recordings
# 3, 4 and 6 legible where their flat-sweep shares fall close together.
OFFSETS = (
    {2: (7, 0), 3: (8, -7), 4: (-9, 6), 5: (7, 0), 6: (-8, -1),
     7: (7, 1), 8: (-5, 8), 34: (7, 0)},
    {2: (-8, 1), 3: (8, 5), 4: (-10, 6), 5: (7, 0), 6: (-8, -7),
     7: (7, -1), 8: (7, -1), 34: (7, 1)},
)


def plot(source, destination):
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9,
                         "axes.linewidth": .6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(4.78, 3.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=.144, right=.975, bottom=.136, top=.85, hspace=.49)
    for ax, (contrast, title), offsets in zip(axes, PANELS, OFFSETS, strict=True):
        values = {(int(r["scenario"]), r["encoder"]): r for r in rows if r["contrast"] == contrast}
        if len(values) != len(offsets) * len(STYLES):
            raise ValueError(f"Incomplete panel for {contrast}")
        for scenario, offset in offsets.items():
            pair = [values[scenario, encoder] for encoder in STYLES]
            (x,) = {float(r["flat_share_pct"]) for r in pair}
            y = [float(r["gps_minus_reference_pp"]) for r in pair]
            ax.vlines(x, min(y), max(y), color=".66", linewidth=.75)
            for value, (_, color, marker, fill) in zip(y, STYLES.values(), strict=True):
                ax.plot(x, value, linestyle="none", marker=marker, color=color,
                        markersize=4, markeredgewidth=.8, markerfacecolor=fill)
            ax.annotate(str(scenario), (x, sum(y)/2), xytext=offset,
                        textcoords="offset points", va="center", ha="center",
                        fontsize=8.2, color=".12")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.5, pad=3)
        ax.set(xlim=(0, 68), ylim=(-25, 16), xticks=range(0, 61, 10),
               yticks=(-20, -10, 0, 10))
        ax.axhline(0, ls="--", color=".42", lw=.65, zorder=0)
        ax.grid(axis="y", color=".9", linewidth=.45)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(width=.55, length=2.5, pad=2)
    fig.text(.022, .50, "Miss-rate difference (percentage points)", rotation=90,
             ha="center", va="center")
    axes[-1].set_xlabel("Held-out sweeps with peak-to-median ratio ≤ 3 dB (%)", labelpad=4)
    handles = [Line2D([], [], label=name, color=color, marker=marker, markerfacecolor=fill,
                      linestyle="none", markersize=4, markeredgewidth=.8)
               for name, color, marker, fill in STYLES.values()]
    fig.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(.54, .998),
               frameon=False, handlelength=1, handletextpad=.2, columnspacing=1.3)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, metadata={"Title": "Beam-power profiles and two-bit GPS effects",
                                       "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "results/recordings.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.output)
