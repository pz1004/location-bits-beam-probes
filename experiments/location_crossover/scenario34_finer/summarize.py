"""Paired failure counts and descriptive pass bootstrap for the forward GPS pilot."""

from collections import defaultdict

import numpy as np

from ..intervals import confidence_bands
from ..transfer_32_33.replay import PROTOCOL as BOOTSTRAP_PROTOCOL


METHODS = ("signed", "pooled", "coarse_signed", "coarse_pooled", "radio", "fixed_radio")
DIRECTIONS = ("increasing", "decreasing", "unknown")
PRIMARY = ("signed_minus_pooled", "signed_minus_radio")


def counts(rows):
    n = len(rows)
    misses = {m: sum(int(row[f"{m}_miss"]) for row in rows) for m in METHODS}
    pairs = (("signed", "pooled"), ("signed", "radio"), ("pooled", "radio"),
             ("signed", "coarse_signed"), ("pooled", "coarse_pooled"), ("signed", "fixed_radio"))
    comparisons = {}
    for policy, comparator in pairs:
        win = sum(int(row[f"{policy}_miss"]) < int(row[f"{comparator}_miss"]) for row in rows)
        loss = sum(int(row[f"{policy}_miss"]) > int(row[f"{comparator}_miss"]) for row in rows)
        difference = misses[policy] - misses[comparator]
        if difference != loss - win:
            raise ValueError("Paired differences require binary failure indicators")
        pair = {"repaired": win, "introduced": loss, "difference_count": difference,
                "difference_pp": 100 * difference / n if n else None}
        if comparator in ("pooled", "coarse_signed", "coarse_pooled"):
            pair["changed_actions"] = sum(int(row[policy]) != int(row[comparator]) for row in rows)
        comparisons[f"{policy}_minus_{comparator}"] = pair
    return {"scored": n, "passes": len({row["pass_id"] for row in rows}), "misses": misses,
            "risk_pct": {m: 100 * c / n if n else None for m, c in misses.items()},
            "comparisons": comparisons}


def summarize(rows):
    rows = list(rows)
    if len({int(row["id"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate scored target ID")
    by_pass = defaultdict(list)
    for row in rows:
        if (row["direction"] not in DIRECTIONS
                or any(int(row[f"{m}_miss"]) not in (0, 1) for m in METHODS)):
            raise ValueError("Invalid displacement state or outcome")
        if int(row["segment"]) != 4 or row["direction"] == "unknown":
            if any(row[p] != row[q] or row[f"{p}_miss"] != row[f"{q}_miss"]
                   for p, q in (("signed", "pooled"), ("coarse_signed", "coarse_pooled"))):
                raise ValueError("Signed and pooled must agree outside segment 4 and at unknown sign")
        by_pass[int(row["pass_id"])].append(row)

    pass_ids = sorted(by_pass)
    s4 = [row for row in rows if int(row["segment"]) == 4]
    if not s4:
        raise ValueError("No scored segment-4 sweep for the primary comparisons")
    per_pass = {p: counts([r for r in by_pass[p] if int(r["segment"]) == 4]) for p in pass_ids}
    positive = [p for p in pass_ids if per_pass[p]["scored"]]
    sizes = np.array([per_pass[p]["scored"] for p in positive])
    deltas = np.array([[per_pass[p]["comparisons"][name]["difference_count"] for name in PRIMARY]
                       for p in positive])
    estimate, low, high = confidence_bands(sizes, deltas, BOOTSTRAP_PROTOCOL, scenario=34)
    bootstrap = {name: {"estimate_pp": float(100 * estimate[i]), "low_pp": float(100 * low[i]),
                        "high_pp": float(100 * high[i])} for i, name in enumerate(PRIMARY)}
    bootstrap.update({"positive_pass_ids": positive,
                      "decisions": {"beats_pooled": bool(high[0] < 0), "matches_radio": bool(high[1] <= 0)}})

    omissions = {}
    for p in pass_ids:
        remaining = counts([r for r in s4 if int(r["pass_id"]) != p])
        omissions[p] = {"scored": remaining["scored"],
                        **{name: remaining["comparisons"][name]["difference_pp"] for name in PRIMARY}}
    return {"segment4": counts(s4), "all_road": counts(rows),
            "segment4_by_direction": {d: counts([r for r in s4 if r["direction"] == d]) for d in DIRECTIONS},
            "segment4_by_pass": per_pass, "segment4_leave_one_pass_out": omissions,
            "segment4_bootstrap": bootstrap}
