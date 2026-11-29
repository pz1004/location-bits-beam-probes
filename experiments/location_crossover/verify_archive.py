"""Verify the two primary comparisons from bundled pass counts and selected probe powers."""

import argparse
import csv
import json

import numpy as np

from .intervals import crossover, difference_bands
from .run import HERE, METHODS
from . import scenario34_score
from .transfer_32_33.replay import digest


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def scenario_2():
    results = HERE / "results"
    protocol = json.loads((HERE / "protocol.json").read_text())
    passes = [r for r in read_rows(results / "pass_misses.csv") if r["scenario"] == "2"]
    summary, = (r for r in read_rows(results / "crossovers.csv") if r["scenario"] == "2")
    recorded = {int(r["bits"]): r for r in read_rows(results / "risk_by_budget.csv")
                if r["scenario"] == "2"}
    sizes = [int(r["frames"]) for r in passes]
    budgets = protocol["bits"]
    columns = ["radio", *(f"{method}_{b}" for method in METHODS for b in budgets)]
    counts = np.array([[int(r[c]) for c in columns] for r in passes])
    estimate, lower, upper = difference_bands(sizes, counts, protocol, scenario=2)
    if len(passes) != int(summary["test_passes"]) or sum(sizes) != int(summary["test_frames"]):
        raise ValueError("Scenario 2 pass counts disagree with the archived cohort")
    totals = dict(zip(columns, counts.sum(axis=0).tolist(), strict=True))
    for b in budgets:
        actual_rates = [100 * totals[c] / sum(sizes)
                        for c in ("radio", f"equal_frequency_{b}", f"learned_{b}")]
        saved_rates = [float(recorded[b][f"{m}_failure_pct"]) for m in ("radio", *METHODS)]
        np.testing.assert_allclose(actual_rates, saved_rates, rtol=0, atol=1e-10)
    report = {"passes": len(passes), "sweeps": sum(sizes), "radio_misses": totals["radio"]}
    margin = protocol["margin_pp"] / 100
    j = budgets.index(2)
    contrasts = ("equal_minus_radio", "learned_minus_radio")
    for i, (method, contrast) in enumerate(zip(METHODS, contrasts, strict=True)):
        observed = crossover(estimate[i], budgets, margin)
        demonstrated = crossover(upper[i], budgets, margin)
        if (str(observed) != summary[f"{method}_observed_bits"]
                or str(demonstrated) != summary[f"{method}_ci_high_bits"]):
            raise ValueError(f"Scenario 2 crossover disagrees for {method}")
        values = 100 * np.array([estimate[i, j], lower[i, j], upper[i, j]])
        expected = [float(recorded[2][f"{contrast}_{k}_pp"]) for k in ("diff", "ci_low", "ci_high")]
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-10)
        report[method] = {"one_bit_misses": totals[f"{method}_1"], "two_bit_misses": totals[f"{method}_2"],
                          "first_observed_bits": observed, "first_demonstrated_bits": demonstrated,
                          "two_bit_minus_radio_pp": values[0], "simultaneous_95_ci_pp": values[1:].tolist()}
    return report


def scenario_34():
    folder = HERE / "scenario34_results"
    saved = json.loads((folder / "score/results.json").read_text())
    freeze = json.loads((folder / "freeze.json").read_text())
    if (digest(folder / "freeze.json") != saved["freeze_sha256"]
            or digest(folder / "actions.csv") != freeze["action_sha256"]):
        raise ValueError("Scenario 34 score and committed actions disagree")
    targets = read_rows(folder / "score/target_outcomes.csv")
    committed = {r["id"]: r for r in read_rows(folder / "actions.csv")}
    if len({r["id"] for r in targets}) != len(targets) or len(targets) != saved["scored"]:
        raise ValueError("Scenario 34 scored cohort disagrees with the archive")
    for target in targets:
        action = committed[target["id"]]
        if any(target[k] != value for k, value in action.items()):
            raise ValueError(f"Scenario 34 sweep {target['id']} differs from the committed action")

    methods = scenario34_score.METHODS
    peak = np.array([float(r["oracle_power"]) for r in targets])
    powers = np.array([[float(r[f"{m}_power"]) for m in methods] for r in targets])
    if (not np.isfinite(peak).all() or np.any(peak <= 0) or not np.isfinite(powers).all()
            or np.any(powers < 0) or np.any(powers > peak[:, None])):
        raise ValueError("Scenario 34 selected powers are inconsistent with the sweep maxima")
    failures = powers < peak[:, None] * 10 ** (-3 / 10)
    np.testing.assert_array_equal(failures, [[int(r[f"{m}_missed"]) for m in methods] for r in targets])
    misses = dict(zip(methods, failures.sum(axis=0).tolist(), strict=True))
    pass_ids = np.array([int(r["pass_id"]) for r in targets])
    passes = read_rows(folder / "score/pass_misses.csv")
    pass_rows = []
    for row in passes:
        pid = int(row["pass_id"])
        selected = failures[pass_ids == pid]
        counts = selected.sum(axis=0)
        if len(selected) != int(row["scored"]) or counts.tolist() != [int(row[m]) for m in methods]:
            raise ValueError(f"Scenario 34 powers disagree with miss counts for pass {pid}")
        pass_rows.append({"pass_id": pid, "scored": len(selected),
                          "learned_minus_equal_count": counts[0] - counts[1],
                          "learned_minus_radio_count": counts[0] - counts[2]})
    if misses != saved["failures"] or len(pass_rows) != saved["represented_passes"]:
        raise ValueError("Scenario 34 totals disagree with the archived score")
    report = {"passes": len(pass_rows), "sweeps": len(targets), "misses": misses}
    intervals = scenario34_score.comparisons(pass_rows, targets, failures)
    for family in ("nominal_bootstrap", "conservative"):
        for name in scenario34_score.COMPARISONS:
            for key in ("estimate_pp", "low_pp", "high_pp"):
                np.testing.assert_allclose(intervals[family][name][key], saved[family][name][key],
                                           rtol=0, atol=1e-10)
        report[family] = intervals[family]
    return report


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps({"scenario_2": scenario_2(), "scenario_34": scenario_34()},
                     indent=2, allow_nan=False))
