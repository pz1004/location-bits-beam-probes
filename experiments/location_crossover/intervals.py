"""Paired, pass-clustered inference for the frozen location crossover protocol."""

import numpy as np


def confidence_bands(pass_sizes, delta_counts, protocol, scenario):
    """Compute simultaneous risk-difference bands from paired miss-count differences.

    Each row is one pass; each column is one member of the comparison family.
    Return three vectors in risk units: point estimates, lower and upper limits.
    """
    sizes = np.asarray(pass_sizes)
    deltas = np.asarray(delta_counts)
    if (sizes.ndim != 1 or not sizes.size or deltas.ndim != 2
            or deltas.shape[0] != sizes.size or not deltas.shape[1]):
        raise ValueError("Expected one positive size and one nonempty row of differences per pass")
    if not np.issubdtype(sizes.dtype, np.integer) or not np.issubdtype(deltas.dtype, np.integer):
        raise ValueError("Pass sizes and count differences must be integers")
    sizes = sizes.astype(np.int64, copy=False)
    deltas = deltas.astype(np.int64, copy=False)
    if np.any(sizes <= 0) or np.any(deltas < -sizes[:, None]) or np.any(deltas > sizes[:, None]):
        raise ValueError("Count differences must lie within plus or minus each positive pass size")
    estimate = deltas.sum(axis=0) / sizes.sum()
    if sizes.size < protocol["minimum_test_passes_for_bootstrap"]:
        lower = np.full_like(estimate, -1.0)
        upper = np.full_like(estimate, 1.0)
    else:
        rng = np.random.default_rng(protocol["bootstrap_seed_base"] + scenario)
        draws = rng.integers(sizes.size, size=(protocol["bootstrap_draws"], sizes.size))
        deviations = np.empty(len(draws))
        # Each bootstrap replicate uses the same pass indices for all contrasts.
        # Batching bounds the size of the gathered miss-count matrix.
        for start in range(0, len(draws), 2048):
            indices = draws[start : start + 2048]
            rates = deltas[indices].sum(axis=1) / sizes[indices].sum(axis=1)[:, None]
            deviations[start : start + len(indices)] = np.abs(rates - estimate).max(axis=1)
        radius = np.quantile(deviations, protocol["confidence"], method="higher")
        lower = np.maximum(-1.0, estimate - radius)
        upper = np.minimum(1.0, estimate + radius)

    return estimate, lower, upper


def difference_bands(pass_sizes, pass_miss_counts, protocol, scenario):
    """Compute bands for equal minus radio, learned minus radio, and learned minus equal."""
    sizes = np.asarray(pass_sizes)
    counts = np.asarray(pass_miss_counts)
    budgets = len(protocol["bits"])
    if sizes.ndim != 1 or counts.shape != (sizes.size, 1 + 2 * budgets):
        raise ValueError("Expected one size and one row of miss counts per pass")
    if not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("Miss counts must be integers")
    if np.any(counts < 0) or np.any(counts > sizes[:, None]):
        raise ValueError("Miss counts must lie between zero and each pass size")
    counts = counts.astype(np.int64, copy=False)
    radio = counts[:, :1]
    equal = counts[:, 1 : 1 + budgets]
    learned = counts[:, 1 + budgets :]
    zero_bit = protocol["bits"].index(0)
    if not np.array_equal(equal[:, zero_bit], learned[:, zero_bit]):
        raise ValueError("Zero-bit methods must have identical per-pass miss counts")
    deltas = np.concatenate([equal - radio, learned - radio, learned - equal], axis=1)
    estimate, lower, upper = confidence_bands(sizes, deltas, protocol, scenario)
    lower[2 * budgets + zero_bit] = upper[2 * budgets + zero_bit] = 0.0
    return estimate.reshape(3, budgets), lower.reshape(3, budgets), upper.reshape(3, budgets)


def crossover(values, bits, margin):
    """First eligible tested budget, or the above-range label, in risk units."""
    if len(values) != len(bits) or not len(bits):
        raise ValueError("Need one risk difference per tested budget")
    eligible = [int(b) for value, b in zip(values, bits) if value <= margin]
    return min(eligible) if eligible else f">{max(bits)}"
