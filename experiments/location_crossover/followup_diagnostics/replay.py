"""Reconcile fixed-pair coverage, startup subgroups and pass signs on the original sweeps."""

import argparse
from math import comb
from pathlib import Path

import numpy as np

from baselines.location_bits import DEFAULT_DATA
from ..acquisition_tracking.cohorts import load_cohort
from ..all_pairs_review import beam_misses, read_rows
from ..run import HERE, METHODS, write_csv
from ..transfer_32_33.replay import DEFAULT_DATA as TRANSFER_DATA


def archive_rows(path, cohort):
    rows = [r for r in read_rows(path) if int(r["scenario"]) == cohort.scenario]
    keyed = {(int(r["pass_id"]), int(r["id"])): r for r in rows}
    keys = list(zip(cohort.passes, cohort.ids, strict=True))
    if len(keyed) != len(rows) or len(keys) != len(set(keys)) or set(keys) != set(keyed):
        raise ValueError(f"Sweep IDs differ in {path} for Scenario {cohort.scenario}")
    return [keyed[k] for k in keys]


def column(rows, key):
    return np.array([int(r[key]) for r in rows])


def reconcile(cohort):
    selected = archive_rows(HERE / "radio_selection/results/score/sweeps.csv", cohort)
    trace = archive_rows(HERE / "acquisition_tracking/results/score/tracker_sweeps.csv", cohort)
    failures = beam_misses(cohort.power)
    row = np.arange(len(failures))
    policies = {method: failures[row, cohort.commands[method]] for method in METHODS}
    policies["radio"] = failures[:, cohort.pair].all(axis=1)
    for policy, archive, prefix in (("tracker", trace, "tracker"), ("selected_radio", selected, "selected")):
        pair = [column(archive, prefix + suffix) for suffix in ("_1", "_2")]
        policies[policy] = failures[row, pair[0]] & failures[row, pair[1]]
    for policy, outcomes in policies.items():
        if not np.array_equal(outcomes, column(selected, policy + "_missed")):
            raise ValueError(f"Archive mismatch for {cohort.scenario} {policy}")
    first = np.r_[True, cohort.passes[1:] != cohort.passes[:-1]]
    startup = column(trace, "startup").astype(bool)
    if (not np.array_equal(first, [r["reset_reason"] == "pass_start" for r in trace])
            or not np.all(startup[first]) or np.any(policies["radio"][startup] != policies["tracker"][startup])):
        raise ValueError("Pass boundaries or receiver restart outcomes diverged")
    return failures, policies, first, startup


def pair_reference(cohort, failures, fixed):
    left, right = np.triu_indices(failures.shape[1], k=1)
    misses_per_pair = (failures[:, left] & failures[:, right]).sum(axis=0)
    n_bad = failures.sum(axis=1)
    from_acceptable_counts = int((n_bad * (n_bad - 1) // 2).sum())
    if int(misses_per_pair.sum()) != from_acceptable_counts:
        raise ValueError("Fixed-pair enumeration and uniform-pair expectation differ")
    return dict(scenario=cohort.scenario, sweeps=len(failures), pairs=len(left),
                failed_pair_sweeps=from_acceptable_counts, pair_sweeps=len(failures) * len(left),
                average_pair_miss_pct=100 * misses_per_pair.mean() / len(failures),
                training_pair_misses=int(fixed.sum()), training_pair_miss_pct=100 * fixed.mean())


def profile_strata(cohort, policies):
    peak = cohort.power.max(axis=1)
    median = np.median(cohort.power, axis=1)
    below_three = median >= peak * 10 ** (-3 / 10)
    below_six = median >= peak * 10 ** (-6 / 10)
    groups = (("at_most_3", below_three), ("over_3_to_6", below_six & ~below_three), ("over_6", ~below_six))
    rows = []
    for label, keep in groups:
        for method in METHODS:
            gps, fixed = policies[method][keep], policies["radio"][keep]
            rows.append(dict(scenario=cohort.scenario, peak_to_median_db=label,
                             passes=len(np.unique(cohort.passes[keep])), sweeps=int(keep.sum()),
                             encoder=method, gps_misses=int(gps.sum()), fixed_misses=int(fixed.sum()),
                             gps_wins=int((~gps & fixed).sum()), fixed_wins=int((gps & ~fixed).sum()),
                             both_miss=int((gps & fixed).sum()), both_succeed=int((~gps & ~fixed).sum())))
    return rows


def pass_signs(cohort, policies):
    rows = []
    for radio in ("radio", "tracker", "selected_radio"):
        for method in METHODS:
            diff = policies[method].astype(int) - policies[radio].astype(int)
            totals = np.array([diff[cohort.passes == p].sum() for p in np.unique(cohort.passes)])
            wins, losses = int((totals < 0).sum()), int((totals > 0).sum())
            n = wins + losses
            tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
            p = min(1.0, 2 * tail / 2 ** n) if n else ""
            rows.append(dict(scenario=cohort.scenario, encoder=method, comparator=radio,
                             gps_wins=wins, ties=int((totals == 0).sum()), radio_wins=losses,
                             non_tied=n, p_two_sided_unadjusted=p))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer-data", type=Path, default=TRANSFER_DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = {k: [] for k in ("pair_reference", "profile_strata", "phase_misses", "pass_signs")}
    for scenario in (*range(2, 9), 34):
        cohort = load_cohort(scenario, "test", args.position_data, args.transfer_data)
        failures, policies, first, startup = reconcile(cohort)
        reports["pair_reference"].append(pair_reference(cohort, failures, policies["radio"]))
        reports["profile_strata"].extend(profile_strata(cohort, policies))
        reports["pass_signs"].extend(pass_signs(cohort, policies))
        for phase, mask in (("first_target", first), ("within_pass_restart", startup & ~first),
                            ("continuation", ~startup)):
            counts = {name: int(flags[mask].sum()) for name, flags in policies.items()}
            reports["phase_misses"].append(dict(scenario=scenario, phase=phase,
                                                passes=len(np.unique(cohort.passes[mask])),
                                                sweeps=int(mask.sum()), **counts))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in reports.items():
        write_csv(args.output / (name + ".csv"), rows)


if __name__ == "__main__":
    main()
