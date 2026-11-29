"""Replay one-shot 60 GHz receive-beam selection on the Morais et al. data.

Run with Python 3.11+ and NumPy (tested with 2.2.6). On a fresh machine:

    git clone https://github.com/jmoraispk/Position-Beam-Prediction.git position-data
    git -C position-data checkout a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf
    python3 -m venv .venv
    .venv/bin/python -m pip install numpy==2.2.6
    .venv/bin/python baselines/location_bits.py --data position-data/Gathered_data_DEV

Pass --scenarios 1 2 3 4 5 6 7 8 9 for all scenarios. Pass --audit FILE
to export the held-out decisions. Frame indices and beam indices start at 0.
The original measured powers are used directly, including their noise floor.
"""

import argparse
import csv
from contextlib import nullcontext
from pathlib import Path

import numpy as np


DEFAULT_DATA = Path.home() / ".cache/ai-beamforming/position-data/Gathered_data_DEV"
BITS = range(5)
LOSS_DB = 3.0


def load_array(directory, scenario, field):
    (path,) = directory.glob(f"scenario{scenario}_{field}_1-*.npy")
    return np.load(path, allow_pickle=False)


def road_position(gps, train):
    """Project raw GPS onto a straight road axis fitted on earlier passes."""
    center = gps[train].mean(axis=0)
    north_east = (gps - center) * [1.0, np.cos(np.deg2rad(center[0]))]
    _, _, axes = np.linalg.svd(north_east[train], full_matrices=False)
    axis = axes[0]
    axis = axis * np.sign(axis[np.argmax(np.abs(axis))])
    return north_east @ axis


def best_shortlists(covered):
    """Exact empirical maximum coverage for one beam and two distinct beams."""
    hits = covered.astype(np.int32)
    counts = hits.sum(axis=0)
    first, second = np.triu_indices(covered.shape[1], k=1)
    overlaps = hits.T @ hits
    pair_counts = counts[first] + counts[second] - overlaps[first, second]
    best = pair_counts.argmax()
    # Ascending beam order breaks ties deterministically.
    return [counts.argmax()], [first[best], second[best]]


def paired_difference(reported, radio_only, pass_ids):
    """Frame-weighted risk difference, resampling complete test passes together."""
    _, group = np.unique(pass_ids, return_inverse=True)
    change = reported.astype(int) - radio_only.astype(int)
    totals = np.bincount(group, weights=change)
    sizes = np.bincount(group)
    rng = np.random.default_rng(2026)
    draws = rng.integers(len(sizes), size=(10_000, len(sizes)))
    bootstrap = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return change.mean(), *np.quantile(bootstrap, [0.025, 0.975])


def evaluate(directory, scenario, audit):
    gps = load_array(directory, scenario, "unit2_loc")
    power = load_array(directory, scenario, "unit1_pwr_60ghz")
    sequence = load_array(directory, scenario, "seq_index").astype(int)
    if (power.shape != (len(sequence), 64) or gps.shape != (len(sequence), 2)
            or not np.isfinite(gps).all() or not np.isfinite(power).all()
            or np.any(power <= 0) or np.any(np.diff(sequence) < 0)):
        raise ValueError(f"Unexpected measurement layout or values in scenario {scenario}")

    passes = np.unique(sequence)
    split = len(passes) * 3 // 4
    train = sequence < passes[split]
    test_frames = np.flatnonzero(~train)
    position = road_position(gps, train)
    train_power = power[train]
    covered = train_power >= train_power.max(axis=1, keepdims=True) * 10 ** (-LOSS_DB / 10)
    global_lists = best_shortlists(covered)
    test_power = power[test_frames]
    peak = test_power.max(axis=1)

    print(f"Scenario {scenario} | {split} training passes, {len(passes) - split} test passes, "
          f"{len(test_frames)} test frames")
    print("Location bits | above 3 dB, one probe | above 3 dB, two probes")
    misses = {}
    for bits in BITS:
        quantiles = np.arange(1, 2 ** bits) / 2 ** bits
        cuts = np.unique(np.quantile(position[train], quantiles))
        train_bins = np.searchsorted(cuts, position[train], side="right")
        test_bins = np.searchsorted(cuts, position[test_frames], side="right")
        lists = []
        for region in range(len(cuts) + 1):
            members = train_bins == region
            lists.append(best_shortlists(covered[members]) if members.any() else global_lists)

        rates = []
        for index in range(2):
            probes = np.array([pair[index] for pair in lists])[test_bins]
            selected_power = np.take_along_axis(test_power, probes, axis=1).max(axis=1)
            loss = 10 * np.log10(peak / selected_power)
            misses[bits, probes.shape[1]] = loss > LOSS_DB
            rates.append(misses[bits, probes.shape[1]].mean())
            if audit is not None:
                for i, frame in enumerate(test_frames):
                    audit.writerow((scenario, frame, sequence[frame], bits, test_bins[i],
                                    probes.shape[1], ",".join(map(str, probes[i])),
                                    peak[i], selected_power[i], loss[i]))
        print(f"{bits:13} | {rates[0]:20.2%} | {rates[1]:21.2%}")
    diff, low, high = paired_difference(misses[2, 1], misses[0, 2], sequence[test_frames])
    print(f"2 bits/1 probe minus 0 bits/2 probes: {100 * diff:+.2f} percentage points "
          f"(paired pass-bootstrap 95% interval {100 * low:+.2f} to {100 * high:+.2f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Gathered_data_DEV directory")
    parser.add_argument("--scenarios", type=int, nargs="+", choices=range(1, 10), default=[1, 9])
    parser.add_argument("--audit", type=Path, help="Write per-frame decisions to a new CSV")
    args = parser.parse_args()
    if not args.data.is_dir():
        parser.error(f"Data directory missing: {args.data}. See setup in the script docstring.")
    output = args.audit.open("x", newline="") if args.audit else nullcontext()
    with output as stream:
        audit = csv.writer(stream) if stream else None
        if audit is not None:
            audit.writerow(("scenario", "frame", "pass", "bits", "region", "probes",
                            "beam_indices", "best_of_64", "best_probed", "loss_db"))
        for scenario in args.scenarios:
            evaluate(args.data, scenario, audit)


if __name__ == "__main__":
    main()
