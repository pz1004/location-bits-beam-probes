"""Render training-site geometry and frozen loss curves before and after the 6 dB gate."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from baselines.location_bits import DEFAULT_DATA, load_array

from .. import scenario34_inputs
from ..acquisition_tracking.cohorts import load_cohort
from ..acquisition_tracking.replay import TRANSFER_DATA
from ..run import HERE
from .replay import floor_fit, index_guided

COLORS = ["#006754", "#A34123", "#182D5A"]


def save(fig, path):
    fig.savefig(
        path.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(path.with_suffix(".png"), dpi=170)
    plt.close(fig)


def draw_cells(ax, model, from_local, box):
    """Intersect each true centroid bisector with its two cells within the axis rectangle."""
    centers = np.asarray(model["centers"])
    low = np.asarray(model["scaler_min"])
    scale = np.asarray(model["scaler_max"]) - low
    x0, x1, y0, y1 = box
    xx, yy = np.meshgrid(np.linspace(x0, x1, 251), np.linspace(y0, y1, 151))
    grid = (
        (from_local(np.column_stack([xx.ravel(), yy.ravel()])) - low) / scale
    ).reshape(*xx.shape, 2)
    d = ((grid[:, :, None, :] - centers) ** 2).sum(axis=3)
    for a in range(len(centers)):
        for b in range(a):
            active = np.maximum(d[:, :, a], d[:, :, b]) <= np.min(
                np.delete(d, [a, b], axis=2), axis=2
            )
            delta = np.where(active, d[:, :, a] - d[:, :, b], np.nan)
            if np.any(delta < 0) and np.any(delta > 0):
                ax.contour(
                    xx, yy, delta, levels=[0], colors="0.18", linewidths=1.0, zorder=4
                )


def geometry(out, position, native):
    fig, axes = plt.subplots(
        3, 2, figsize=(5.55, 4.45), gridspec_kw={"height_ratios": [1.6, 1, 1]}
    )
    fig.subplots_adjust(
        left=0.10, right=0.985, bottom=0.16, top=0.86, wspace=0.27, hspace=0.54
    )
    models = json.loads((HERE / "payload_floor/results/maps.json").read_text())
    for j, sc in enumerate((2, 34)):
        fit = load_cohort(sc, "fit", position, native)
        if sc == 34:
            gps_rows, _ = scenario34_inputs.gps_windows(native)
            by_id = {r["id"]: r["gps"] for r in gps_rows}
            gps = np.array([by_id[i] for i in fit.ids])
        else:
            gps = load_array(position, sc, "unit2_loc")[fit.ids]
        center = gps.mean(axis=0)
        scale = np.array([1.0, np.cos(np.radians(center[0]))])
        earth = 111195.0
        _, _, v = np.linalg.svd((gps - center) * scale, full_matrices=False)
        axis = v[0] * np.sign(v[0, np.argmax(np.abs(v[0]))])
        rotation = np.stack([axis, [-axis[1], axis[0]]]).T

        def local(p):
            return ((p - center) * scale * earth) @ rotation

        def inverse(x):
            return ((x @ rotation.T) / scale / earth) + center

        xy = local(gps)
        x, y = xy.T
        floor, *_ = floor_fit(fit.power)
        good = fit.power.max(axis=1) >= floor * 10**0.6
        best = fit.power.argmax(axis=1)
        directions = np.zeros(len(gps), int)
        for pid in np.unique(fit.passes):
            use = fit.passes == pid
            values = x[use]
            ends = max(1, min(5, len(values) // 3))
            net = np.median(values[-ends:]) - np.median(values[:ends])
            directions[use] = np.sign(net)
        ax = axes[0, j]

        def scatter(ax, horizontal, vertical, mask):
            ax.scatter(
                horizontal[mask & ~good],
                vertical[mask & ~good],
                s=3.0,
                c="0.76",
                edgecolors="none",
                rasterized=True,
            )
            return ax.scatter(
                horizontal[mask & good],
                vertical[mask & good],
                s=3.5,
                c=best[mask & good],
                cmap="viridis",
                vmin=0,
                vmax=63,
                edgecolors="none",
                rasterized=True,
            )

        dots = scatter(ax, x, y, np.ones(len(x), bool))
        box = ax.axis()
        map_ = models[str(sc)]
        draw_cells(ax, map_["cells_2"], inverse, box)
        for cut in map_["optimized_2"]["cuts"]:
            ax.axvline(
                cut * earth,
                linewidth=0.9,
                linestyle=(0, (3, 2)),
                color="#9C2F30",
                zorder=5,
            )
        ax.set(xlim=box[:2], ylim=box[2:], title=f"Scenario {sc}")
        ax.title.set_fontweight("bold")
        ax.set_ylabel("Cross-road (m)" if j == 0 else "")
        for ax_i, sign, desc in [(1, 1, "Increasing"), (2, -1, "Decreasing")]:
            ax = axes[ax_i, j]
            mask = directions == sign
            scatter(ax, x, best, mask)
            ax.set(xlim=box[:2], ylim=(-3, 66), yticks=[0, 32, 63])
            ax.set_ylabel("Best beam" if j == 0 else "")
            direction = "→" if sign > 0 else "←"
            ax.set_title(f"{desc} {direction}", loc="left", fontsize=8.4, pad=1)
            if ax_i == 2:
                ax.set_xlabel("Along-road position (m)")
        for ax in axes[:, j]:
            ax.tick_params(labelsize=8, pad=2, length=2)
    cax = fig.add_axes([0.36, 0.955, 0.32, 0.017])
    cb = fig.colorbar(dots, cax=cax, orientation="horizontal", ticks=[0, 32, 63])
    cb.ax.tick_params(labelsize=7, pad=1, length=2)
    fig.text(0.335, 0.966, "Best beam", ha="right", va="center", fontsize=8)
    fig.legend(
        [
            Line2D([0], [0], color="#9C2F30", ls="--"),
            Line2D([0], [0], color="0.18"),
            Line2D([0], [0], marker="o", linestyle="none", color=".72"),
        ],
        ["Optimized cuts", "2-D cell boundaries", "Below 6 dB"],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.4,
        handlelength=1.6,
        columnspacing=1.3,
    )
    save(fig, out / "training_geometry")


def losses(out, position, native):
    guided = index_guided()
    fig, axes = plt.subplots(2, 2, figsize=(5.55, 3.55), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.105, bottom=0.255, right=0.985, top=0.92, wspace=0.12, hspace=0.32
    )
    labels = ["Optimized, one probe", "Guided pair", "Selected RF"]
    keys = ["first_power", "guided_power", "selected_radio_power"]
    for col, sc in enumerate((2, 34)):
        test = load_cohort(sc, "test", position, native)
        fit = load_cohort(sc, "fit", position, native)
        floor, *_ = floor_fit(fit.power)
        peak = test.power.max(axis=1)
        gate = peak >= floor * 10**0.6
        records = [guided[sc, int(i), "learned"] for i in test.ids]
        for row, mask in enumerate((np.ones(len(peak), bool), gate)):
            ax = axes[row, col]
            for field, name, c, ls in zip(keys, labels, COLORS, ["-", "--", ":"]):
                chosen = np.array([float(a[field]) for a in records])
                vals = 10 * np.log10(peak[mask] / chosen[mask])
                xx, cnt = np.unique(vals, return_counts=True)
                yy = 100 * (1 - np.cumsum(cnt) / len(vals))
                if xx[0] > 0:
                    xx = np.r_[0, xx]
                    yy = np.r_[100, yy]
                if xx[-1] > 10:
                    raise ValueError("Tail would be truncated")
                ax.step(
                    np.r_[xx, 10],
                    np.r_[yy, 0],
                    where="post",
                    label=name,
                    c=c,
                    ls=ls,
                    lw=1.12,
                )
            ax.axvline(3, c="0.7", lw=0.6, zorder=0)
            ax.grid(axis="y", color=".89", lw=0.4)
            ax.set_title(
                f"Scenario {sc}, "
                + ("all" if row == 0 else "≥6 dB")
                + f" (n={mask.sum()})",
                fontsize=9,
                loc="left",
                pad=2,
            )
            ax.set(
                xlim=(0, 10),
                ylim=(0, 101),
                xticks=[0, 1, 3, 6, 8, 10],
                yticks=[0, 25, 50, 75, 100],
            )
            ax.tick_params(pad=2, length=2)
    fig.text(
        0.02,
        0.60,
        "Sweeps above loss (%)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=9,
    )
    fig.text(0.55, 0.131, "Measured loss (dB)", ha="center", fontsize=9)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        handlelength=2,
        fontsize=8.4,
    )
    save(fig, out / "gated_loss")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer-data", type=Path, default=TRANSFER_DATA)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    geometry(args.output, args.position_data, args.transfer_data)
    losses(args.output, args.position_data, args.transfer_data)
