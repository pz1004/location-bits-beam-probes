"""Calculate paired summaries and intervals from the archived hybrid sweep outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..all_pairs_review import read_rows
from ..run import HERE, METHODS, write_csv

ARMS = ("hybrid", "matched", "selected")
COMPARATORS = ("matched", "selected")
ENDPOINTS = ("miss_pp", "mean_loss_db")


def tally(scenario, rows):
    arms = [[r for r in rows if r["encoder"] == method] for method in METHODS]
    ids = [[(int(r["id"]), int(r["pass_id"])) for r in arm] for arm in arms]
    if not ids[0] or ids[0] != ids[1] or len(set(ids[0])) != len(ids[0]):
        raise ValueError(f"Unpaired or duplicate outcomes in Scenario {scenario}")
    pass_ids, group, sizes = np.unique([key[1] for key in ids[0]], return_inverse=True, return_counts=True)
    # Last axes represent endpoint, comparator and encoder, respectively.
    totals = np.zeros((len(pass_ids), len(ENDPOINTS), len(COMPARATORS), len(METHODS)))
    passes, summary = [], []
    shared = ("reset_reason", "peak_power", "selected_1", "selected_2", "selected_power")
    if any(any(str(a[k]) != str(b[k]) for k in shared) for a, b in zip(*arms, strict=True)):
        raise ValueError("Unpaired radio results or reset schedule")
    for j, (method, arm) in enumerate(zip(METHODS, arms, strict=True)):
        powers = np.array([[float(r[k + "_power"]) for k in ARMS] for r in arm])
        peak = np.array([float(r["peak_power"]) for r in arm])
        if not np.all((powers > 0) & (powers <= peak[:, None])):
            raise ValueError("Invalid retained power for mean dB loss")
        db = 10 * np.log10(peak[:, None] / powers)
        misses = np.array([[int(r[k + "_miss"]) for k in ARMS] for r in arm])
        if not np.array_equal(db > 3, misses):
            raise ValueError("Saved miss disagrees with reconstructed dB loss")
        started = np.array([bool(r["reset_reason"]) for r in arm])
        if np.any(powers[started] != powers[started, :1]):
            raise ValueError("Every reset must have identical retained powers in all three arms")
        for endpoint, values in enumerate((100 * misses, db)):
            np.add.at(totals[:, endpoint, :, j], group, values[:, :1] - values[:, 1:])
        for scope, use in (("all", np.ones(len(group), dtype=bool)), ("start", started),
                           ("continuing", ~started)):
            for p, pid in enumerate([*pass_ids, None]):
                mask = use if pid is None else use & (group == p)
                count = int(mask.sum())
                line = dict(scenario=scenario, encoder=method, phase=scope, sweeps=count)
                for col, name in enumerate(ARMS):
                    line[name + "_misses"] = int(misses[mask, col].sum())
                    line[name + "_mean_db"] = float(db[mask, col].mean()) if count else None
                if pid is None:
                    summary.append(line)
                else:
                    passes.append(dict(pass_id=int(pid), **line))
    return pass_ids, sizes, totals, passes, summary


def pass_draws(scenario, sizes, totals, protocol):
    rng = np.random.default_rng(protocol["bootstrap_seed_base"] + scenario)
    n = protocol["bootstrap_draws"]
    counts = np.empty(n, dtype=int)
    values = np.empty((n, *totals.shape[1:]))
    for first in range(0, n, 1024):
        stop = min(first + 1024, n)
        indices = rng.integers(len(sizes), size=(stop - first, len(sizes)))
        counts[first:stop] = sizes[indices].sum(axis=1)
        values[first:stop] = totals[indices].sum(axis=1)
    return counts, values


def bands(point, draws, enough, across):
    deviations = np.max(np.abs(draws - point), axis=-1)
    radii = np.quantile(deviations, [0.95, 1 - 0.05/across], axis=0, method="higher")
    output = []
    for k, endpoint in enumerate(ENDPOINTS):
        for c, comparator in enumerate(COMPARATORS):
            for j, method in enumerate(METHODS):
                estimate = point[k, c, j]
                row = dict(encoder=method, comparator=comparator, endpoint=endpoint, difference=estimate)
                for radius, label in zip(radii[:, k, c], ("nominal", "adjusted"), strict=True):
                    if enough:
                        limits = np.array([estimate - radius, estimate + radius])
                        if endpoint == "miss_pp":
                            limits = limits.clip(-100, 100)
                    else:
                        limits = (-100, 100) if endpoint == "miss_pp" else (None, None)
                    row[label+"_low"], row[label+"_high"] = limits
                output.append(row)
    return output


def reports(rows, output):
    spec = json.loads((HERE / "protocol.json").read_text())
    scs = [*spec["scenarios"], 34]
    summary, passes, contrasts, omissions, pooled, members = [], [], [], [], [], {}
    for sc in scs:
        pid, sizes, totals, p, s = tally(sc, [r for r in rows if int(r["scenario"]) == sc])
        passes.extend(p)
        summary.extend(s)
        n, all_totals = sizes.sum(), totals.sum(axis=0)
        draw_n, draw_totals = pass_draws(sc, sizes, totals, spec)
        members[sc] = (n, all_totals, draw_n, draw_totals)
        estimates = all_totals / n
        enough = len(sizes) >= spec["minimum_test_passes_for_bootstrap"]
        for row in bands(estimates, draw_totals / draw_n[:, None, None, None], enough, len(scs)):
            diffs = totals[:, ENDPOINTS.index(row["endpoint"]), COMPARATORS.index(row["comparator"]),
                           METHODS.index(row["encoder"])]
            contrasts.append(dict(scenario=sc, passes=len(sizes), sweeps=n, **row,
                                  hybrid_win_passes=int((diffs < 0).sum()), tied_passes=int((diffs == 0).sum()),
                                  comparator_win_passes=int((diffs > 0).sum())))
            for pass_id, size, delta in zip(pid, sizes, diffs, strict=True):
                omissions.append(dict(scenario=sc, encoder=row["encoder"], comparator=row["comparator"],
                                      endpoint=row["endpoint"], omitted_pass=pass_id, sweeps=n-size,
                                      difference=(diffs.sum()-delta)/(n-size)))
    for group_name, scenarios in (("all_same_epoch", list(range(2, 9))),
                                  ("excluding_design_shared", list(range(3, 8)))):
        records = [members[s] for s in scenarios]
        n = sum(item[0] for item in records)
        for weighting in ("equal_recording", "equal_sweep"):
            if weighting == "equal_recording":
                point = np.mean([t/i for i, t, _, _ in records], axis=0)
                draws = sum(t/i[:, None, None, None] for _, _, i, t in records) / len(records)
            else:
                point = sum(t for _, t, _, _ in records) / n
                draws = sum(t for _, _, _, t in records) / sum(i for _, _, i, _ in records)[:, None, None, None]
            for row in bands(point, draws, True, 1):
                row.pop("adjusted_low")
                row.pop("adjusted_high")
                pooled.append(dict(cohort=group_name, scenarios=" ".join(map(str, scenarios)), sweeps=n,
                                   weighting=weighting, **row))
    for name, data in (("summary", summary), ("passes", passes), ("contrasts", contrasts),
                       ("pass_deletions", omissions), ("pooled", pooled)):
        for row in data:
            for key, value in row.items():
                if isinstance(value, (float, np.floating)):
                    row[key] = f"{value:.9f}"
        write_csv(output / f"{name}.csv", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps", type=Path, default=Path(__file__).with_name("results") / "sweeps.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reports(read_rows(args.sweeps), args.output)
