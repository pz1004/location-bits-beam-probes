"""Small-sample sensitivity estimators for paired pass totals. All effects are in pp."""

from functools import lru_cache
import math

import numpy as np


@lru_cache(maxsize=None)
def t_critical(df, tail):
    """Positive Student t quantile. Integrate the integer-df tail on a finite angle."""
    if df < 1 or not 0 < tail < 0.5:
        raise ValueError('Expected positive degrees of freedom and a one-sided tail below 0.5')
    # For T > x >= 0, change variables x = sqrt(df) cot(angle).
    # The resulting density is C sin(angle)^(df-1) on (0, pi/2).
    nodes, weights = np.polynomial.legendre.leggauss(48)
    constant = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    low, high = 0.0, math.pi / 2
    for _ in range(54):
        angle = (low + high) / 2
        mass = constant * angle / 2 * (weights @ np.sin(angle / 2 * (nodes + 1)) ** (df - 1))
        if mass < tail:
            low = angle
        else:
            high = angle
    return math.sqrt(df) / math.tan((low + high) / 2)


def paired_ratio(sizes, differences):
    """Last dimension contains passes; works for a batch of simulated studies as well."""
    groups = sizes.shape[-1]
    total = sizes.sum(axis=-1)
    ratio = differences.sum(axis=-1) / total
    residuals = differences - ratio[..., None] * sizes
    se = np.sqrt(groups / (groups - 1) * (residuals ** 2).sum(axis=-1)) / total
    return 100 * ratio, 100 * se


def random_effects(estimates, variances):
    """Intercept-only REML, unmodified Hartung–Knapp, t_(R-2) prediction limits."""
    number = len(estimates)
    if number < 3 or np.any(variances <= 0):
        raise ValueError('Prediction limits need at least three positive sampling variances')

    def summaries(variance):
        weights = 1 / (variances + variance)
        mean = weights @ estimates / weights.sum()
        q = weights @ (estimates - mean) ** 2
        # Twice the restricted negative log likelihood, up to an additive constant.
        objective = np.log(variances + variance).sum() + np.log(weights.sum()) + q
        slope = weights.sum() - (weights @ weights) / weights.sum() - np.sum((weights * (estimates - mean)) ** 2)
        return objective, slope, mean, q / ((number - 1) * weights.sum())

    # Locate candidate minima on a logarithmic grid, include zero, then refine.
    # Beyond this bound increasing tau^2 cannot decrease the REML objective:
    # w_max / w_min < 2, Q' contribution <= R w_max^2 range(y)^2,
    # and sum(w)-sum(w^2)/sum(w) >= (R-1) w_min.
    bound = 8 * max(variances.max(), np.ptp(estimates) ** 2, 1.0)
    grid = np.r_[0.0, np.geomspace(min(variances.min(), 1.0) * 1e-8, bound, 129)]
    slopes = np.array([summaries(tau2)[1] for tau2 in grid])
    candidates = [0.0]
    for j in range(len(grid) - 1):
        if not slopes[j] < 0 <= slopes[j+1]:
            continue
        a, b = grid[j], grid[j + 1]
        for _ in range(60):
            middle = (a + b) / 2
            if summaries(middle)[1] < 0:
                a = middle
            else:
                b = middle
        candidates.append((a + b) / 2)
    tau2 = min(candidates, key=lambda v: summaries(v)[0])
    _, _, mean, var_mean = summaries(tau2)
    ci_half = t_critical(number - 1, 0.025) * math.sqrt(var_mean)
    pi_half = t_critical(number - 2, 0.025) * math.sqrt(var_mean + tau2)
    return dict(mean_pp=mean, tau_pp=math.sqrt(tau2), mean_low_pp=mean-ci_half,
                mean_high_pp=mean+ci_half, prediction_low_pp=mean-pi_half,
                prediction_high_pp=mean+pi_half)
