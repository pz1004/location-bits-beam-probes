"""Exploratory reweighting of the frozen transfer results by traversal.

Each pass contributes its own learned-minus-comparator failure rate. Whole-pass
resamples give each sampled pass equal weight; the two contrasts within one
direction share the maximum absolute centered deviation critical value.
"""

import argparse
from pathlib import Path

import numpy as np

from ..intervals import confidence_bands
from ..run import write_csv
from .analyze import HERE, forward, integer_rows, read_json


def evaluate(train, test):
    run = HERE.parent / f"transfer_{train}_{test}" / "results"
    passes = integer_rows(run / "pass_misses.csv")
    published = read_json(run / "results.json")
    sizes = np.array([r["frames"] for r in passes])
    methods = ("equal", "radio")
    differences = np.array([[r["learned"] - r[m] for m in methods] for r in passes])
    if len({r["pass_id"] for r in passes}) != published["passes"] or sizes.sum() != published["scored"]:
        raise ValueError("The pass table differs from the frozen cohort")
    for method in (*methods, "learned"):
        if sum(r[method] for r in passes) != published["misses"][method]:
            raise ValueError(f"Failure totals differ for {method}")

    protocol = forward.PROTOCOL
    primary = np.array(confidence_bands(sizes, differences, protocol, test)).T
    for method, band in zip(methods, primary, strict=True):
        original = published["simultaneous_95_percent"][f"learned_minus_{method}"]
        expected = [original[k] for k in ("diff_pp", "ci_low_pp", "ci_high_pp")]
        np.testing.assert_allclose(100 * band, expected, atol=1e-10, rtol=0)

    rates = differences / sizes[:, None]
    estimate = rates.mean(axis=0)
    rng = np.random.default_rng(protocol["bootstrap_seed_base"] + test)
    indices = rng.integers(len(passes), size=(protocol["bootstrap_draws"], len(passes)))
    resampled = rates[indices].mean(axis=1)
    radius = np.quantile(np.abs(resampled - estimate).max(axis=1), protocol["confidence"], method="higher")
    equal_pass = np.column_stack((estimate, np.maximum(-1, estimate - radius), np.minimum(1, estimate + radius)))
    rows = []
    for label, bands in (("primary_per_sweep", primary), ("exploratory_per_pass", equal_pass)):
        for method, (point, lower, upper) in zip(methods, 100 * bands, strict=True):
            rows.append({"train": train, "test": test, "passes": len(passes), "sweeps": int(sizes.sum()),
                         "weighting": label, "contrast": f"learned_minus_{method}", "estimate_pp": point,
                         "simultaneous_ci_low_pp": lower, "simultaneous_ci_high_pp": upper})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results/pass_weight_sensitivity.csv")
    args = parser.parse_args()
    rows = evaluate(32, 33) + evaluate(33, 32)
    write_csv(args.output, rows)
