"""Describe the selectivity of the 3 dB endpoint on the original held-out sweeps."""

import argparse
from pathlib import Path

import numpy as np

from ..acquisition_tracking.cohorts import load_cohort
from ..all_pairs_review import beam_misses, read_rows
from ..run import HERE, write_csv


ARCHIVE = Path(__file__).resolve().parent / "results"
SCENARIOS = (*range(2, 9), 34)


def features(position_data, native_data):
    rows = []
    for scenario in SCENARIOS:
        cohort = load_cohort(scenario, "test", position_data, native_data)
        acceptable = (~beam_misses(cohort.power)).sum(axis=1)
        peaks = cohort.power.max(axis=1)
        medians = np.median(cohort.power, axis=1)
        for target, group, count, peak, median in zip(
                cohort.ids, cohort.passes, acceptable, peaks, medians, strict=True):
            rows.append(dict(scenario=scenario, id=int(target), pass_id=int(group),
                             acceptable_beams=int(count), peak=float(peak), median=float(median)))
    return rows


def summarize(rows):
    selected = read_rows(HERE / "radio_selection/results/score/sweeps.csv")
    strata = read_rows(HERE / "followup_diagnostics/results/profile_strata.csv")

    def key(row):
        return int(row["scenario"]), int(row["pass_id"]), int(row["id"])

    keys = {key(row) for row in rows}
    if len(keys) != len(rows) or len(selected) != len(rows) or keys != {key(row) for row in selected}:
        raise ValueError("Sweep IDs and pass groups differ from the original radio comparison")

    result = []
    for scenario in SCENARIOS:
        subset = [r for r in rows if int(r["scenario"]) == scenario]
        (mode,) = {r["mode"] for r in selected if int(r["scenario"]) == scenario}
        n = len(subset)
        counts = np.array([int(r["acceptable_beams"]) for r in subset])
        peak = np.array([float(r["peak"]) for r in subset])
        median = np.array([float(r["median"]) for r in subset])
        if not np.all((counts >= 1) & (counts <= 64) & (peak > 0) & (median >= 0) & (median <= peak)):
            raise ValueError(f"Unexpected beam count or measured powers in Scenario {scenario}")
        n3, n6 = (int(np.sum(median >= peak * 10 ** (-threshold / 10))) for threshold in (3, 6))
        prior = {r["peak_to_median_db"]: int(r["sweeps"]) for r in strata
                 if int(r["scenario"]) == scenario and r["encoder"] == "learned"}
        if (n3, n6 - n3, n - n6) != (prior["at_most_3"], prior["over_3_to_6"], prior["over_6"]):
            raise ValueError(f"Peak-to-median strata differ from the original replay in Scenario {scenario}")
        q25, q50, q75 = np.quantile(counts, [0.25, 0.5, 0.75], method="linear")
        result.append(dict(scenario=scenario, passes=len({int(r["pass_id"]) for r in subset}),
                           sweeps=n, acceptable_q25=q25, acceptable_median=q50, acceptable_q75=q75,
                           peak_median_le3_count=n3, peak_median_le6_count=n6,
                           peak_median_le3_pct=100 * n3 / n, peak_median_le6_pct=100 * n6 / n,
                           selected_radio=mode))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, nargs=2, metavar=("GATHERED_DATA_DEV", "NATIVE"),
                        help="Recompute sweep features from the original measurements")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = features(*args.measurements) if args.measurements else read_rows(ARCHIVE / "sweeps.csv")
    summary = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "sweeps.csv", rows)
    write_csv(args.output / "recordings.csv", summary)


if __name__ == "__main__":
    main()
