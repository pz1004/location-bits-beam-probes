"""Summarize the paired forward-pass replay on the original unknown-sign sweeps."""

import numpy as np

from ..intervals import confidence_bands
from ..transfer_32_33.replay import PROTOCOL as BOOTSTRAP_PROTOCOL

POLICIES = ("frozen", "availability", "history", "radio")
PAIR = (24, 40)


def savings(rows, baseline):
    repaired = sum(int(r[baseline + "_miss"]) > int(r["history_miss"]) for r in rows)
    introduced = sum(int(r[baseline + "_miss"]) < int(r["history_miss"]) for r in rows)
    saved = repaired - introduced
    return {"changed": sum(int(r[baseline]) != int(r["history"]) for r in rows),
            "repaired": repaired, "introduced": introduced, "net_saved": saved,
            "saved_pp": 100 * saved / len(rows) if rows else None}


def counts(rows):
    n = len(rows)
    misses = {p: sum(int(r[p + "_miss"]) for r in rows) for p in POLICIES}
    excess = misses["history"] - misses["radio"]
    eligible = [r for r in rows if int(r["frozen"]) in PAIR]
    transitions = {}
    for before, after in ((24, 40), (40, 24)):
        switched = [r for r in rows if (int(r["frozen"]), int(r["history"])) == (before, after)]
        transitions[f"{before}_to_{after}"] = savings(switched, "frozen")
    return {"n": n, "eligible_24_40": len(eligible),
            "full_history": sum(int(r["n_prior_times"]) >= 3 for r in rows),
            "eligible_24_40_with_history": sum(int(r["n_prior_times"]) >= 3 for r in eligible),
            "misses": misses, "risk_pct": {p: 100 * v / n if n else None for p, v in misses.items()},
            "saved_vs_frozen": savings(rows, "frozen"),
            "saved_vs_availability": savings(rows, "availability"),
            "remaining_radio_gap": {"excess": excess, "gap_pp": 100 * excess / n if n else None},
            "switches_by_direction": transitions}


def summarize(rows, pass_ids):
    rows = list(rows)
    by_pass = {int(p): [] for p in pass_ids}
    if len({int(r["id"]) for r in rows}) != len(rows) or not rows:
        raise ValueError("Expected a nonempty cohort of unique sweep IDs")
    for r in rows:
        frozen = int(r["frozen"])
        missing = int(r["n_prior_times"]) < 3
        if any(int(r[p + "_miss"]) not in (0, 1) for p in POLICIES):
            raise ValueError("Invalid failure indicator")
        for p in ("history", "availability"):
            command = int(r[p])
            if command != frozen and (missing or frozen not in PAIR or command not in PAIR):
                raise ValueError("A switch falls outside the frozen 24/40 eligibility rule")
        same_beam_miss = {}
        for p in ("frozen", "availability", "history"):
            beam, miss = int(r[p]), int(r[p + "_miss"])
            if same_beam_miss.setdefault(beam, miss) != miss:
                raise ValueError("Identical beam choices have inconsistent outcomes")
        by_pass[int(r["pass_id"])].append(r)

    total = counts(rows)
    per_pass = {p: counts(group) for p, group in by_pass.items()}
    positive = [p for p, group in by_pass.items() if group]
    sizes = np.array([per_pass[p]["n"] for p in positive])
    deltas = np.array([[per_pass[p]["saved_vs_frozen"]["net_saved"],
                        per_pass[p]["remaining_radio_gap"]["excess"]] for p in positive])
    point, low, high = confidence_bands(sizes, deltas, BOOTSTRAP_PROTOCOL, scenario=34)
    names = ("frozen_minus_history", "history_minus_radio")
    bootstrap = {name: {"estimate_pp": float(100 * point[i]), "low_pp": float(100 * low[i]),
                        "high_pp": float(100 * high[i])} for i, name in enumerate(names)}
    bootstrap.update(positive_pass_ids=positive, improves_frozen=bool(low[0] > 0),
                     matches_radio=bool(high[1] <= 0))
    omissions = {}
    for p in positive:
        n = total["n"] - per_pass[p]["n"]
        saved = total["saved_vs_frozen"]["net_saved"] - per_pass[p]["saved_vs_frozen"]["net_saved"]
        gap = total["remaining_radio_gap"]["excess"] - per_pass[p]["remaining_radio_gap"]["excess"]
        omissions[p] = {"n": n, "saved": saved, "radio_excess": gap,
                        "saved_pp": 100 * saved / n if n else None,
                        "radio_gap_pp": 100 * gap / n if n else None}
    return {"all": total, "by_pass": per_pass, "leave_one_pass_out": omissions, "bootstrap": bootstrap}
