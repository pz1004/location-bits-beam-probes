"""Paired whole-pass confidence bands for the frozen budget and radio comparison."""

from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np

from ..intervals import confidence_bands, crossover
from ..run import METHODS


def bonferroni_bands(sizes, deltas, protocol, scenario, n_recordings):
    estimate = deltas.sum(axis=0) / sizes.sum()
    if len(sizes) < protocol["minimum_test_passes_for_bootstrap"]:
        return np.full_like(estimate, -1), np.full_like(estimate, 1)
    rng = np.random.default_rng(protocol["bootstrap_seed_base"] + scenario)
    draws = rng.integers(len(sizes), size=(protocol["bootstrap_draws"], len(sizes)))
    deviations = np.empty((len(draws), deltas.shape[1]))
    for start in range(0, len(draws), 2048):
        indices = draws[start:start + 2048]
        rates = deltas[indices].sum(axis=1) / sizes[indices].sum(axis=1)[:, None]
        deviations[start:start + len(indices)] = np.abs(rates - estimate)
    widths = np.quantile(deviations, 1 - 0.05 / (n_recordings * deltas.shape[1]), axis=0, method="higher")
    return np.maximum(-1, estimate - widths), np.minimum(1, estimate + widths)


def exact_scenario2(sizes, deltas, keys, n_recordings):
    """Resolve simulation error at the borderline result by exhausting the nine-pass bootstrap."""
    if len(sizes) != 9:
        raise ValueError("The reference empirical distribution has nine passes")
    combinations = np.asarray(list(combinations_with_replacement(range(9), 9)))
    weights = np.array([factorial(9) // prod(factorial(n) for n in np.bincount(indices))
                        for indices in combinations], dtype=np.int64)
    if weights.sum() != 9 ** 9:
        raise ValueError("Multiset multiplicities do not account for the nine-pass bootstrap")
    estimate = deltas.sum(axis=0) / sizes.sum()
    rates = deltas[combinations].sum(axis=1) / sizes[combinations].sum(axis=1)[:, None]
    deviations = np.abs(rates - estimate).max(axis=1)
    order = np.argsort(deviations)
    quantile = 1 - 0.05 / n_recordings
    index = np.searchsorted(np.cumsum(weights[order]), quantile * weights.sum())
    radius = deviations[order[index]]
    return {"scenario": 2, "estimation": "Complete empirical whole-pass bootstrap distribution, conditional "
            "on the observed nine passes. Removes Monte Carlo simulation error only.",
            "combinations": len(combinations), "ordered_draws": int(weights.sum()), "quantile": quantile,
            "joint_radius_pp": 100 * radius,
            "intervals_pp": {k: {"estimate": 100 * e, "low": 100 * max(-1, e - radius),
                                  "high": 100 * min(1, e + radius)} for k, e in zip(keys, estimate, strict=True)}}


def analyze(passes, protocol, fixed_crossovers, fixed_familywise):
    scenario = passes[0]["scenario"]
    budgets = protocol["bits"]
    n_recordings = len(protocol["scenarios"])
    keys = [f"{method}_{b}" for method in METHODS for b in budgets if method == METHODS[0] or b]
    sizes = np.array([p["sweeps"] for p in passes])
    counts = np.array([[p[k] for k in keys] for p in passes])
    radio = np.array([p["selected_radio"] for p in passes])
    deltas = counts - radio[:, None]
    exact = exact_scenario2(sizes, deltas, keys, n_recordings) if scenario == 2 else None
    bands = {}
    for name, groups in (("within", 1), ("adjusted", n_recordings)):
        adjusted = dict(protocol, confidence=1 - 0.05 / groups)
        estimate, low, high = confidence_bands(sizes, deltas, adjusted, scenario)
        bands[name] = (low, high)
        bands[f"bonferroni_{name}"] = bonferroni_bands(sizes, deltas, protocol, scenario, groups)
    totals = counts.sum(axis=0)
    common = dict(scenario=scenario, mode=passes[0]["mode"], passes=len(passes), sweeps=int(sizes.sum()),
                  fixed_misses=sum(p["fixed"] for p in passes), selected_radio_misses=int(radio.sum()))
    summaries, contrasts = [], []
    for method in METHODS:
        indices = [keys.index(f"{method}_{b}" if b else keys[0]) for b in budgets]
        summary = dict(**common, encoder=method,
                       fixed_observed_bits=fixed_crossovers[f"{method}_observed_bits"],
                       fixed_within_bits=fixed_crossovers[f"{method}_ci_high_bits"],
                       fixed_adjusted_bits=fixed_familywise[method]["seven_scenario_demonstrated_bits"],
                       selected_observed_bits=crossover(estimate[indices], budgets, 0))
        for name, (_, high) in bands.items():
            summary[f"selected_{name}_bits"] = crossover(high[indices], budgets, 0)
        summaries.append(summary)
        for b, i in zip(budgets, indices, strict=True):
            row = dict(**common, encoder=method, bits=b, gps_misses=int(totals[i]),
                       gps_minus_fixed_misses=int(totals[i]) - common["fixed_misses"],
                       gps_minus_selected_misses=int(deltas[:, i].sum()), estimate_pp=100 * estimate[i],
                       pass_wins=int((deltas[:, i] < 0).sum()), pass_ties=int((deltas[:, i] == 0).sum()),
                       pass_losses=int((deltas[:, i] > 0).sum()))
            for name, (low, high) in bands.items():
                row[f"{name}_low_pp"] = 100 * low[i]
                row[f"{name}_high_pp"] = 100 * high[i]
            contrasts.append(row)
    return summaries, contrasts, exact
