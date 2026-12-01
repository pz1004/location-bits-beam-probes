"""Draw the one-bit action map for Scenario 3 from its two frozen training tables."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STUDY = Path(__file__).resolve().parent.parent


def plot(output):
    policies = json.loads((STUDY / "results/policies.json").read_text())
    frozen = json.loads((STUDY / "guided_probes/results/freeze.json").read_text())
    table = next(row for row in policies["scenarios"]["3"]["learned"] if row["bits"] == 2)
    segments = frozen["scenarios"]["3"]["models"]["learned"]["segments"]
    if [row["primary"] for row in segments] != table["beams_zero_based"]:
        raise ValueError("The road segments and the guided primary commands disagree")
    pairs = [tuple(sorted((row["primary"], row["challenger"]))) for row in segments]
    codebook = sorted(set(pairs))
    if len(codebook) != 2:
        raise ValueError("The fitted map must have two distinct unordered pairs")

    # The frozen PCA coordinate uses degrees with a cosine-scaled longitude.
    cuts = [6_371_000 * math.radians(value) for value in table["cuts"]]
    left = cuts[0] - (cuts[1] - cuts[0])
    right = cuts[-1] + (cuts[-1] - cuts[-2])
    edges = [left, *cuts, right]

    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.76, 1.18))
    fig.subplots_adjust(left=0.25, right=0.985, bottom=0.035, top=0.968)
    ax.set(xlim=(left, right), ylim=(0, 1))
    ax.axis("off")

    ax.text((left + right) / 2, 0.98, "Vehicle projects GPS fix onto road (m from training mean)",
            ha="center", va="top")
    ax.annotate("", xy=(right, 0.60), xytext=(left, 0.60),
                arrowprops={"arrowstyle": "<->", "shrinkA": 0, "shrinkB": 0, "lw": 0.65})
    for cut in cuts:
        ax.plot([cut, cut], [0.039, 0.64], lw=0.57, color="0.70")
        ax.text(cut, 0.675, f"{cut:.1f}".replace("-", "−"), ha="center", va="bottom")
    for label, level in [("Vehicle sends bit", 0.402), ("Receiver probes", 0.135)]:
        ax.text(-0.325, level, label, ha="left", va="center", transform=ax.transAxes)
    for left_edge, right_edge, pair in zip(edges[:-1], edges[1:], pairs):
        midpoint = (left_edge + right_edge) / 2
        ax.text(midpoint, 0.402, str(codebook.index(pair)), ha="center", va="center",
                fontweight="bold", fontsize=10)
        ax.text(midpoint, 0.135, f"{{{pair[0]}, {pair[1]}}}", ha="center", va="center")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "Frozen one-bit receive-beam commands in Scenario 3",
                                  "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args().output)
