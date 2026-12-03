"""Exact empirical maximum coverage by a fixed number of beams on one test cohort."""

from itertools import combinations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import bmat, csr_array, eye


def packed_coverage(covered):
    return [int.from_bytes(x, "little") for x in np.packbits(covered.T, axis=1, bitorder="little")]


def greedy(masks, q):
    reached = 0
    beams = []
    for _ in range(q):
        pick = max((j for j in range(len(masks)) if j not in beams),
                   key=lambda j: (reached | masks[j]).bit_count())
        beams.append(pick)
        reached |= masks[pick]
    return beams, reached.bit_count()


def enumerate_sets(masks, q):
    hits, winner = -1, None
    if q == 1:
        i = max(range(len(masks)), key=lambda j: masks[j].bit_count())
        return [i], masks[i].bit_count()
    for js in combinations(range(len(masks)), q):
        if q == 2:
            a, b = js
            count = (masks[a] | masks[b]).bit_count()
        elif q == 4:
            a, b, c, d = js
            count = (masks[a] | masks[b] | masks[c] | masks[d]).bit_count()
        else:
            raise ValueError("Exhaustive enumeration covers q = 1, 2 and 4")
        if count > hits:
            winner, hits = js, count
    return list(winner), hits


def exact_cover(covered):
    """Return certificates and greedy feasible controls for q = 1, 2, ..., 64."""
    masks = packed_coverage(covered)
    patterns, weights = np.unique(covered, axis=0, return_counts=True)
    p, beams = patterns.shape
    # Variables are beam inclusion x (binary) and coverage per unique pattern y
    # (continuous). At an optimum y = min(1, A x), since all weights are positive.
    A = bmat([[csr_array(np.ones((1, beams))), csr_array((1, p))],
              [-csr_array(patterns, dtype=float), eye(p, format="csr")]], format="csc")
    rows = []
    for q in (1, 2, 4, 8, 16, 32, 64):
        gp, gh = greedy(masks, q)
        if q <= 4:
            chosen, hits = enumerate_sets(masks, q)
            method = "exhaustive"
        elif gh == len(covered):
            chosen, hits, method = gp, gh, "all sweeps covered; zero-miss certificate"
        else:
            result = milp(np.r_[np.zeros(beams), -weights], integrality=np.r_[np.ones(beams), np.zeros(p)],
                          bounds=Bounds(0, 1), constraints=LinearConstraint(
                              A, np.r_[q, np.full(p, -np.inf)], np.r_[q, np.zeros(p)]),
                          options={"mip_rel_gap": 0.})
            if not result.success:
                raise RuntimeError(result.message)
            chosen = np.flatnonzero(result.x[:beams] > .5).tolist()
            hits = int(covered[:, chosen].any(axis=1).sum())
            if abs(-result.fun - hits) > 1e-5 or -result.mip_dual_bound >= hits + 1 - 1e-5:
                raise RuntimeError("Missing optimality certificate")
            method = "HiGHS optimal MILP"
        if len(chosen) != q or hits != covered[:, chosen].any(axis=1).sum() or gh > hits:
            raise AssertionError("Invalid witness or optimality result")
        rows.append(dict(q=q, floor=len(covered)-hits, greedy_misses=len(covered)-gh,
                         optimal_beams=" ".join(map(str, chosen)), method=method))
    return rows
