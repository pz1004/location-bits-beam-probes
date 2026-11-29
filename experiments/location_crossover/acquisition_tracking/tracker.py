"""Two-probe RF tracker with training-only forward selection of exploration depth."""

import numpy as np

from baselines.location_bits import best_shortlists


DEPTHS = (1, 4, 63)
POWER_RATIO = 10 ** (-3 / 10)


def _timeline(ids, passes, times_us, tied):
    ids, passes = np.asarray(ids), np.asarray(passes)
    if (not ids.size or ids.ndim != 1 or passes.shape != ids.shape
            or not np.issubdtype(ids.dtype, np.integer)
            or not np.issubdtype(passes.dtype, np.integer)
            or np.any(np.diff(ids) <= 0) or np.any(np.diff(passes) < 0)):
        raise ValueError("Expected strictly increasing target IDs in ordered passes")
    ties = np.zeros(ids.size, dtype=bool) if tied is None else np.array(tied, dtype=bool)
    if ties.shape != ids.shape:
        raise ValueError("Expected one timestamp tie flag per target")
    if times_us is not None:
        times_us = np.asarray(times_us)
        if times_us.shape != ids.shape or not np.issubdtype(times_us.dtype, np.integer):
            raise ValueError("Expected one integer timestamp (microseconds) per target")
        same_pass = passes[1:] == passes[:-1]
        delta = np.diff(times_us)
        if np.any(same_pass & (delta < 0)):
            raise ValueError("Within-pass clock regression")
        equals = same_pass & (delta == 0)
        ties[1:] |= equals
        ties[:-1] |= equals
    elif ties.any():
        raise ValueError("Timestamp tie flags require a clock")
    return ids, passes, times_us, ties


def _gap_threshold(ids, passes, times_us):
    if times_us is None:
        return None
    delta = np.diff(times_us)
    eligible = (np.diff(ids) == 1) & (np.diff(passes) == 0) & (delta > 0)
    if not eligible.any():
        raise ValueError("No positive adjacent training interval for the clock cutoff")
    return 3 * float(np.median(delta[eligible]))


def _reset_reasons(ids, passes, times_us, tied, cutoff):
    if (times_us is None) != (cutoff is None):
        raise ValueError("Clock availability differs from tracker fit")
    reasons = np.full(len(ids), "", dtype=object)
    for i in range(len(ids)):
        if tied[i]:
            reasons[i] = "tied_epoch"
        elif i == 0 or passes[i - 1] != passes[i]:
            reasons[i] = "pass_start"
        elif tied[i - 1]:
            reasons[i] = "after_tied_epoch"
        elif ids[i] != ids[i - 1] + 1:
            reasons[i] = "skipped_target"
        elif times_us is not None and times_us[i] - times_us[i - 1] > cutoff:
            reasons[i] = "clock_gap"
    return reasons


def _training_rule(powers, ids, passes, times_us, tied):
    cutoff = _gap_threshold(ids, passes, times_us)
    reasons = _reset_reasons(ids, passes, times_us, tied, cutoff)
    covered = powers >= powers.max(axis=1, keepdims=True) * POWER_RATIO
    _, pair = best_shortlists(covered)
    adjacent = reasons[1:] == ""
    current = covered[1:][adjacent].astype(np.int32)
    newly_missed = covered[:-1][adjacent] & ~covered[1:][adjacent]
    transitions = newly_missed.astype(np.int32).T @ current
    complements = (~covered).astype(np.int32).T @ covered.astype(np.int32)
    ranks = []
    beams = np.arange(64)
    for incumbent in beams:
        order = np.lexsort((beams, -complements[incumbent], -transitions[incumbent]))
        ranks.append(order[order != incumbent].tolist())
    return {
        "startup_pair": [int(i) for i in pair],
        "challengers": ranks,
        "gap_threshold_us": cutoff,
        "training_adjacent_transitions": int(adjacent.sum()),
    }


def _trace(rule, depth, reasons, measure):
    """The decision loop can request only its two powers, after fixing both commands."""
    first, second, chosen = (np.empty(len(reasons), dtype=int) for _ in range(3))
    selected = np.empty(len(reasons))
    incumbent = None
    next_rank = 0
    for i, reset in enumerate(reasons):
        if reset:
            a, b = rule["startup_pair"]
            next_rank = 0
        else:
            a = incumbent
            b = rule["challengers"][a][next_rank]
            next_rank = (next_rank + 1) % depth
        power_a, power_b = measure(i, a, b)
        winner = a if power_a > power_b or (power_a == power_b and a < b) else b
        if winner != incumbent:
            next_rank = 0
        incumbent = winner
        first[i], second[i], chosen[i] = a, b, winner
        selected[i] = max(power_a, power_b)
    return {"first": first, "second": second, "chosen": chosen, "selected_power": selected,
            "startup": reasons != "", "reset_reason": reasons}


def _probe_trace(rule, depth, reasons, powers):
    def measure(i, a, b):
        return powers[i, a], powers[i, b]

    return _trace(rule, depth, reasons, measure)


def _power_array(powers, size):
    powers = np.asarray(powers)
    if (powers.shape != (size, 64) or not np.isfinite(powers).all()
            or np.any(powers < 0) or np.any(powers.max(axis=1) <= 0)):
        raise ValueError("Expected one complete, nonnegative 64-beam sweep with a positive peak per row")
    return powers


def fit_tracker(powers, ids, passes, *, times_us=None, tied=None):
    """Return serializable rankings and fold choices fitted exclusively on training passes."""
    ids, passes, times_us, tied = _timeline(ids, passes, times_us, tied)
    powers = _power_array(powers, len(ids))
    totals = dict.fromkeys(DEPTHS, 0)
    blocks = np.array_split(np.unique(passes), 4)
    if any(not block.size for block in blocks):
        raise ValueError("Four chronological training-pass blocks are required")
    folds = []
    for block in blocks[1:]:
        fit = passes < block[0]
        valid = np.isin(passes, block)
        fit_time = None if times_us is None else times_us[fit]
        valid_time = None if times_us is None else times_us[valid]
        rule = _training_rule(powers[fit], ids[fit], passes[fit], fit_time, tied[fit])
        reasons = _reset_reasons(ids[valid], passes[valid], valid_time, tied[valid], rule["gap_threshold_us"])
        valid_power = powers[valid]
        threshold = POWER_RATIO * valid_power.max(axis=1)
        fold_counts = {}
        for depth in DEPTHS:
            trace = _probe_trace(rule, depth, reasons, valid_power)
            count = int(np.count_nonzero(trace["selected_power"] < threshold))
            totals[depth] += count
            fold_counts[str(depth)] = count
        folds.append({"fit_passes": np.unique(passes[fit]).tolist(), "validation_passes": block.tolist(),
                      "sweeps": int(valid.sum()), "startup_pair": rule["startup_pair"],
                      "gap_threshold_us": rule["gap_threshold_us"], "misses_by_depth": fold_counts})
    final = _training_rule(powers, ids, passes, times_us, tied)
    final.update(depth=min(DEPTHS, key=totals.get), fit_passes=np.unique(passes).tolist(),
                 fit_sweeps=len(ids), folds=folds,
                 validation_misses_by_depth={str(d): n for d, n in totals.items()})
    return final


def score_tracker(policy, powers, ids, passes, *, times_us=None, tied=None):
    """Replay a frozen rule, then score the resulting powers against the sweep peaks."""
    ids, passes, times_us, tied = _timeline(ids, passes, times_us, tied)
    powers = _power_array(powers, len(ids))
    reasons = _reset_reasons(ids, passes, times_us, tied, policy["gap_threshold_us"])
    trace = _probe_trace(policy, policy["depth"], reasons, powers)
    trace["missed"] = trace["selected_power"] < POWER_RATIO * powers.max(axis=1)
    return trace


def verify_tracker(policy, powers, ids, passes, *, times_us=None, tied=None):
    """Test unprobed-power invariance and independently replay every uninterrupted episode."""
    trace = score_tracker(policy, powers, ids, passes, times_us=times_us, tied=tied)
    size = len(ids)
    if np.any(trace["first"] == trace["second"]):
        raise AssertionError("Repeated probe within a decision")
    probes = np.column_stack((trace["first"], trace["second"]))
    starts = trace["startup"].nonzero()[0]
    if starts[0] != 0 or np.any(probes[starts] != policy["startup_pair"]):
        raise AssertionError("Startup commands differ from the fitted fixed pair")
    original = np.asarray(powers)
    # Make every unprobed measurement strictly stronger than either original probe.
    # This changes the sweep peak used by the scorer while preserving observed feedback.
    changed = np.broadcast_to(1.0 + original.max(axis=1, keepdims=True), original.shape).copy()
    rows = np.arange(size)[:, None]
    changed[rows, probes] = original[rows, probes]
    modified = score_tracker(policy, changed, ids, passes, times_us=times_us, tied=tied)
    fields = ("first", "second", "chosen", "selected_power")
    if any(not np.array_equal(trace[k], modified[k]) for k in fields):
        raise AssertionError("Unobserved powers influenced the selected probes or feedback")
    for start, stop in zip(starts, [*starts[1:], size], strict=True):
        section = slice(start, stop)
        fresh = _probe_trace(policy, policy["depth"], trace["reset_reason"][section], original[section])
        if any(not np.array_equal(trace[k][section], fresh[k]) for k in fields):
            raise AssertionError("State crossed a reset")
    return {"decisions_checked": size, "unprobed_values_perturbed": 62 * size,
            "perturbed_command_changes": 0, "episodes_replayed_in_isolation": len(starts),
            "isolated_episode_command_changes": 0}
