"""Paired score summaries and six-pass sensitivity for fixed Scenario 34 policies."""

from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np

from ..pass_conditional_intervals import conditional_bands
from ..scenario34_history import summarize as development


def fixed_profile(rows, comparator):
    actions = [{"pass_id": int(r["pass_id"]), "learned": int(r["history"]),
                "equal": int(r[comparator]), "radio_1": int(r["radio_1"]),
                "radio_2": int(r["radio_2"])} for r in rows]
    failures = np.asarray([[int(r[k + "_miss"]) for k in ("history", comparator, "radio")]
                           for r in rows], dtype=bool)
    bands = conditional_bands(actions, failures)
    negative = bands["learned_minus_equal"]
    return {
        comparator + "_minus_history": {"estimate_pp": -negative["estimate_pp"],
                                       "low_pp": -negative["high_pp"], "high_pp": -negative["low_pp"]},
        "history_minus_radio": bands["learned_minus_radio"],
    }


def exact_bootstrap(groups, comparator):
    """Enumerate counts of pass resamples; weights equal the number of ordered draws."""
    sizes = np.array([len(g) for g in groups])
    diffs = np.array([[sum(int(r[comparator + "_miss"]) - int(r["history_miss"]) for r in g),
                       sum(int(r["history_miss"]) - int(r["radio_miss"]) for r in g)] for g in groups])
    point = diffs.sum(axis=0) / sizes.sum()
    k = len(groups)
    total_draws = k**k
    deviations = []
    for sample in combinations_with_replacement(range(k), k):
        multiplicity = np.bincount(sample, minlength=k)
        weight = factorial(k) // prod(factorial(int(x)) for x in multiplicity)
        rates = (multiplicity @ diffs) / (multiplicity @ sizes)
        deviations.append((float(np.max(np.abs(rates - point))), weight))
    if sum(weight for _, weight in deviations) != total_draws:
        raise ValueError("Incomplete enumeration of pass resamples")
    count = 0
    for radius, weight in sorted(deviations):
        count += weight
        if count * 100 >= 95 * total_draws:
            break
    bands = {}
    for name, estimate in zip((comparator + "_minus_history", "history_minus_radio"), point, strict=True):
        bands[name] = {"estimate_pp": float(100 * estimate), "low_pp": float(100 * max(-1, estimate - radius)),
                       "high_pp": float(100 * min(1, estimate + radius))}
    return {**bands, "ordered_draws": total_draws, "multiplicity_patterns": len(deviations),
            "common_radius_pp": 100 * radius}


def summarize(rows, pass_ids):
    rows = list(rows)
    report = development.summarize(rows, pass_ids)
    positive = report["bootstrap"]["positive_pass_ids"]
    groups = [[r for r in rows if int(r["pass_id"]) == p] for p in positive]
    for r in rows:
        miss = int(r["original_miss"])
        if miss not in (0, 1) or (int(r["original"]) == int(r["history"]) and miss != int(r["history_miss"])):
            raise ValueError("Invalid original coarse comparator outcome")
    report["conditional"] = fixed_profile(rows, "frozen")
    report["empirical_bootstrap_sensitivity"] = exact_bootstrap(groups, "frozen")
    report["coarse_comparator"] = {
        "original_misses": sum(int(r["original_miss"]) for r in rows),
        "saved_vs_original": development.savings(rows, "original"),
        "conditional": fixed_profile(rows, "original"),
        "empirical_bootstrap_sensitivity": exact_bootstrap(groups, "original"),
    }
    return report
