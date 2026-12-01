"""Two-probe receiver with ordered challenger priorities."""

from itertools import permutations
import numpy as np

from ..acquisition_tracking.tracker import POWER_RATIO, _timeline, _reset_reasons


def reset_reasons(cohort, gap_us):
    timeline = _timeline(cohort.ids, cohort.passes, cohort.times_us, cohort.tied)
    return _reset_reasons(*timeline, gap_us)


def repeat_order(order, size):
    return np.broadcast_to(order, (size, 2))


def trace(startup, reasons, priority, measure):
    """The synchronous measurement interface returns only the two requested powers."""
    commands = np.empty((len(reasons), 2), dtype=int)
    winners = np.empty(len(reasons), dtype=int)
    retained = np.empty(len(reasons))
    incumbent = None
    for i, reason in enumerate(reasons):
        if reason:
            a, b = startup
        else:
            a = incumbent
            first, second = priority[i]
            b = second if first == incumbent else first
        if a is None or a == b:
            raise ValueError("Missing incumbent or duplicated probe")
        pa, pb = measure(i, a, b)
        incumbent = a if pa > pb or (pa == pb and a < b) else b
        commands[i] = a, b
        winners[i] = incumbent
        retained[i] = max(pa, pb)
    return commands, winners, retained


def run_trace(startup, reasons, priority, power):
    return trace(startup, reasons, priority, lambda i, a, b: (power[i, a], power[i, b]))


def fit_control(train, reasons, menu):
    if len(menu) != 4 or len(set(menu)) != 4:
        raise ValueError("Expected four distinct candidate beams")
    cutoff = train.power.max(axis=1) * POWER_RATIO
    orders = []
    for order in permutations(sorted(menu), 2):
        priority = repeat_order(order, len(reasons))
        _, _, retained = run_trace(train.pair, reasons, priority, train.power)
        orders.append(dict(order=list(order), training_misses=int((retained < cutoff).sum())))
    best = min(orders, key=lambda r: (r["training_misses"], r["order"]))
    return dict(order=best["order"], candidates=orders)


def verify_trace(startup, reasons, priority, power, original):
    commands, _, _ = original
    starts = np.flatnonzero(reasons != "")
    if not len(starts) or starts[0] != 0 or np.any(commands[starts] != startup):
        raise ValueError("Incorrect startup or restart probes")
    altered = np.broadcast_to(power.max(axis=1, keepdims=True) + 1, power.shape).copy()
    rows = np.arange(len(power))[:, None]
    altered[rows, commands] = power[rows, commands]
    replay = run_trace(startup, reasons, priority, altered)
    if any(not np.array_equal(a, b) for a, b in zip(original, replay, strict=True)):
        raise ValueError("Unprobed powers influenced the policy")
    for first, stop in zip(starts, [*starts[1:], len(reasons)], strict=True):
        block = slice(first, stop)
        replay = run_trace(startup, reasons[block], priority[block], power[block])
        if any(not np.array_equal(a[block], b) for a, b in zip(original, replay, strict=True)):
            raise ValueError("A reset leaked information from an earlier episode")
    return dict(sweeps=len(power), episodes=len(starts), unprobed_values_perturbed=62 * len(power),
                altered_commands=0, altered_retained_powers=0)
