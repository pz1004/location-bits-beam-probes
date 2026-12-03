"""Restricted Rademacher pass bootstrap-t for ratios and joint confidence envelopes.

Inverting the max-t test at a candidate *vector* yields a joint set. For its
reported simultaneous component limits, bound the randomization critical value
uniformly in all unknown ratios as described in envelope_max. This gives a
conservative outer rectangle, not the exact componentwise projection.
"""

import functools

import numpy as np


@functools.lru_cache(maxsize=3)
def signs(g):
    # Negating all weights leaves a two-sided maximum unchanged.
    half = np.arange(1 << (g - 1), dtype=np.uint32)[:, None]
    return 1.0 - 2.0 * ((half >> np.arange(g, dtype=np.uint32)) & 1)


def critical(draws, alpha):
    index = len(draws) - 1 - int(np.floor(alpha * len(draws)))
    return np.partition(draws, index)[index]


def scores(n, d, theta, w):
    """At H0 form restricted pass residuals, refit each signed bootstrap ratio,
    then studentize using the resulting unrestricted cluster residuals. The
    common sqrt(G/(G-1)) factor cancels from all randomization comparisons."""
    r = d - n[:, None] * theta
    a = w @ r
    m = (w @ (n[:, None] * r)) / n.sum()
    ss = (r * r).sum(axis=0) - 2 * a * m + (n @ n / n.sum() ** 2) * a * a
    tol = (r * r).sum(axis=0) * 2.0e-14
    return np.divide(
        abs(a),
        np.sqrt(np.maximum(ss, 0)),
        out=np.where(abs(a) > 1.0e-12, np.inf, 0.0),
        where=ss > tol,
    )


def envelope_max(n, d, weights=None):
    """Max per weight over family and all real null ratios. For each component,
    restricted residuals span a subspace of dimension at most two. The numerator
    is linear and squared refitted denominator quadratic on that subspace.
    The Rayleigh quotient supremum is u' A^{-1} u (an upper bound at singularity).
    """
    n = np.asarray(n, float)
    d = np.asarray(d, float)
    u = n / np.linalg.norm(n)
    rest = d - u[:, None] * (u @ d)
    lengths = np.linalg.norm(rest, axis=0)
    full = lengths > 1.0e-11 * np.maximum(1.0, np.linalg.norm(d, axis=0))
    v = rest[:, full] / lengths[full]
    basis = np.column_stack((u, v))
    weights = signs(len(n)) if weights is None else weights
    total = n.sum()
    nn = (n @ n) / (total * total)
    ans = np.empty(len(weights))
    for idx in range(0, len(weights), 16384):
        w = weights[idx : idx + 16384]
        a = w @ basis
        b = w @ (basis * (n / total)[:, None])
        diag = 1.0 - 2.0 * a * b + nn * a * a
        t0 = np.divide(
            a[:, 0] ** 2,
            diag[:, 0],
            out=np.full(len(a), np.inf),
            where=diag[:, 0] > 1.0e-12,
        )
        if v.shape[1]:
            x = a[:, :1]
            y = a[:, 1:]
            cross = -x * b[:, 1:] - y * b[:, :1] + nn * x * y
            aa = diag[:, :1]
            bb = diag[:, 1:]
            det = aa * bb - cross * cross
            num = bb * x * x - 2.0 * cross * x * y + aa * y * y
            t2 = np.divide(num, det, out=np.full_like(det, np.inf), where=det > 1.0e-12)
            t0 = np.maximum(t0, np.max(t2, axis=1))
        ans[idx : idx + len(w)] = np.sqrt(np.maximum(0, t0))
    return ans


def family(n, d, alphas=(0.05,), bounds=(-np.inf, np.inf)):
    """Rows are independent passes. Scale d to desired output units beforehand."""
    n = np.asarray(n, float)
    d = np.asarray(d, float)
    if n.ndim != 1 or d.ndim != 2 or d.shape[0] != len(n) or min(n) <= 0:
        raise ValueError("Invalid paired family")
    maxima = envelope_max(n, d)
    return intervals(n, d, maxima, alphas, bounds)


def intervals(n, d, maxima, alphas, bounds):
    out = []
    for alpha in alphas:
        c = critical(maxima, alpha)
        for j, dj in enumerate(d.T):
            est = dj.sum() / n.sum()
            se = np.linalg.norm(dj - est * n) / n.sum()
            half = c * se if np.isfinite(c) else np.inf
            out.append(
                {
                    "column": j,
                    "alpha": alpha,
                    "estimate": est,
                    "low": max(bounds[0], est - half),
                    "high": min(bounds[1], est + half),
                    "wins": int((dj < -1.0e-9).sum()),
                    "ties": int((abs(dj) <= 1.0e-9).sum()),
                    "losses": int((dj > 1.0e-9).sum()),
                    "critical": c,
                    "passes": len(n),
                    "sweeps": int(n.sum()),
                }
            )
    return out
