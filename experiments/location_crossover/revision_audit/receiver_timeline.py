"""Draw the beam-selection receiver and its modeled update timeline."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def draw(output):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "font.size": 8.5})
    fig = plt.figure(figsize=(4.78, 3.02))
    ax = fig.add_axes((.018, .02, .964, .96), xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    ink = "#212c33"
    blue = "#315b6a"

    ax.text(0, 96, "(a) Vehicle-to-roadside beam selection", weight="bold", fontsize=9.4)
    for x, width, title, detail in (
        (0, 29, "Vehicle", "GNSS fix → fitted map"),
        (52, 48, "Roadside receiver", "Shared decoder · one RF chain · 64 beams"),
    ):
        ax.add_patch(Rectangle((x, 71), width, 19, lw=.7, ec=blue, fc="#edf3f4"))
        ax.text(x + width / 2, 84, title, ha="center", va="center", weight="bold", color=ink)
        ax.text(x + width / 2, 76, detail, ha="center", va="center", color=ink, fontsize=8)
    ax.annotate("", xy=(52, 79), xytext=(29, 79),
                arrowprops={"arrowstyle": "->", "lw": .9, "color": blue,
                            "shrinkA": 1.5, "shrinkB": 1.5})
    ax.text(40.5, 82, r"$b$-bit uplink", ha="center", va="bottom", fontsize=8.3)
    rows = (
        ("Replace a probe", "Location selects one beam."),
        ("Guide two probes", "Location selects a pair or the winner’s challenger."),
        ("RF only", "A fixed pair or prior probe powers determine both beams."),
    )
    for y, (name, rule) in zip((64, 57, 50), rows, strict=True):
        ax.text(0, y, name, va="center", color=ink, weight="bold", fontsize=8.3)
        ax.text(28, y, rule, va="center", fontsize=8.3)

    ax.text(0, 38.5, "(b) One update with serial probes", weight="bold", fontsize=9.4)
    stages = (
        (0, 21, "Message", r"$T_m$", "#e6edef"),
        (21, 30, r"Probe $k$ beams", r"$kT_p$", "#c8d9dc"),
        (51, 49, "Data on best measured beam", r"$T_u - T_m - kT_p$", "#f1f1ee"),
    )
    for start, width, name, duration, color in stages:
        ax.add_patch(Rectangle((start, 12), width, 20, fc=color, ec=ink, lw=.6))
        ax.text(start + width/2, 25, name, ha="center", va="center", fontsize=8.4)
        ax.text(start + width/2, 17, duration, ha="center", va="center", fontsize=9)
    ax.plot([0, 0, 100, 100], [9.2, 6.6, 6.6, 9.2], color=ink, lw=.6, clip_on=False)
    ax.text(50, 6.5, r"Update interval $T_u$", va="center", ha="center", color=ink,
            bbox={"facecolor":"white", "edgecolor":"none", "pad":1.9}, fontsize=8.5)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
