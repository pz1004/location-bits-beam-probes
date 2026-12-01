"""Plot paired threshold and mean-loss contrasts for the two guided probes."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


STUDY = Path(__file__).resolve().parents[1]
STYLES = (("equal_frequency", "Equal-frequency GPS", "#005D62", "s", "white", 0.16),
          ("learned", "Learned GPS", "#9D482D", "o", "#9D482D", -0.16))


def read_rows(relative_path):
    with (STUDY / relative_path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def plot(output):
    rates = read_rows("guided_probes/results/inference/contrasts.csv")
    losses = {(row["scenario"], row["encoder"]): row for row in read_rows("receiver_comparison/results/records.csv")
              if row["endpoint"] == "mean_loss_db" and row["gps_probes"] == "2" and row["radio"] == "selected"}
    modes = {row["scenario"]: row["mode"] for row in read_rows("radio_selection/results/score/contrasts.csv")}
    scenarios = sorted({row["scenario"] for row in rates}, key=int)

    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 8.3, "pdf.fonttype": 42,
                         "axes.linewidth": 0.55, "xtick.major.width": 0.55})
    fig, (rate_axis, loss_axis) = plt.subplots(1, 2, figsize=(4.78, 2.95), sharey=True)
    fig.subplots_adjust(left=0.205, right=0.98, top=0.84, bottom=0.17, wspace=0.22)
    labels = []
    for scenario in scenarios:
        site = scenario + ("*" if scenario in ("2", "8") else "")
        radio = "fixed" if modes[scenario] == "fixed" else "tracker"
        labels.append(f"{site}   {radio}")
    y_positions = dict(zip(scenarios, reversed(range(len(scenarios)))))
    rate_axis.set_yticks(list(y_positions.values()), labels)
    rate_axis.set_xlim(-33, 17)
    rate_axis.set_xticks([-30, -20, -10, 0, 10])
    loss_axis.set_xlim(-1.4, .65)
    loss_axis.set_xticks([-1.0, -0.5, 0, 0.5])
    for ax, title, xlabel in ((rate_axis, "(a)  3 dB miss rate", "Difference (percentage points)"),
                              (loss_axis, "(b)  Mean loss", "Difference (dB)")):
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=4)
        ax.set_xlabel(xlabel, labelpad=2)
        ax.set_ylim(-0.5, len(scenarios) - 0.48)
        ax.axvline(0, color="0.39", linestyle="--", linewidth=0.6, zorder=0)
        ax.axhline(0.5, color="0.65", linewidth=0.55, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2, pad=2)
    for encoder, name, color, marker, fill, offset in STYLES:
        for row in (r for r in rates if r["encoder"] == encoder):
            scenario = row["scenario"]
            loss = losses[scenario, encoder]
            y = y_positions[scenario] + offset
            lo, hi = float(row["adjusted_low_pp"]), float(row["adjusted_high_pp"])
            if (lo, hi) == (-100, 100):
                # Both limits exceed this panel. Display the endpoints in the caption.
                left, right = rate_axis.get_xlim()
                rate_axis.hlines(y, left+1, right-1, color=color, linewidth=0.75)
                rate_axis.plot([left+1], [y], "<", color=color, markersize=3.1)
                rate_axis.plot([right-1], [y], ">", color=color, markersize=3.1)
            else:
                rate_axis.hlines(y, lo, hi, color=color, linewidth=1)
            if loss["nominal_low"]:
                loss_axis.hlines(y, float(loss["nominal_low"]), float(loss["nominal_high"]), color=color, linewidth=1)
            for ax, estimate in ((rate_axis, row["difference_pp"]), (loss_axis, loss["difference"])):
                ax.plot(float(estimate), y, marker=marker, markeredgecolor=color, markerfacecolor=fill,
                        ms=3.8, mew=0.8)
    handles = [Line2D([], [], color=color, marker=marker, markerfacecolor=fill, markersize=3.8,
                      linewidth=1, label=name) for _, name, color, marker, fill, _ in STYLES]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.58, 1.02))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args().output)
