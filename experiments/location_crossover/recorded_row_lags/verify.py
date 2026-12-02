"""Reconcile archived row-lag commands to their source IDs and recompute paired outcomes and bands."""

import json
from pathlib import Path

import numpy as np

from ..all_pairs_review import read_rows
from ..intervals import confidence_bands
from ..run import HERE, METHODS
from ..transfer_32_33.replay import digest
from .replay import LAGS

RESULTS = Path(__file__).resolve().parent / "results"


def verify():
    budget = HERE / "budget_radio/results/sweeps.csv"
    audit = json.loads((RESULTS / "audit.json").read_text())
    if digest(budget) != audit["archive_sweep_sha256"] or digest(HERE / "results/policies.json") != audit["policy_sha256"]:
        raise ValueError("The original policy or action source changed")
    old = {(int(r["scenario"]), int(r["id"])): r for r in read_rows(budget)}
    sweeps = read_rows(RESULTS / "sweeps.csv")
    wanted = {(sc, i) for (sc, i), r in old.items() if 3 <= sc <= 8 and all(
        (sc, i - lag) in old and old[sc, i - lag]["pass_id"] == r["pass_id"] for lag in LAGS)}
    if wanted != {(int(r["scenario"]), int(r["id"])) for r in sweeps} or len(wanted) != len(sweeps):
        raise ValueError("Matched released-row cohorts differ")
    keys = ("n", "fixed", "lag_zero", "lagged", "changed", "repairs", "new_misses")
    tallies = {}
    for r in sweeps:
        sc, idx, pid = (int(r[k]) for k in ("scenario", "id", "pass_id"))
        original = old[sc, idx]
        if (r["pass_id"], r["fixed"]) != (original["pass_id"], original["fixed"]):
            raise ValueError("Parent pass or fixed radio changed")
        # Compare also to any original budget command on this target probing the same beam.
        available = {original[f"{m}_{b}_beam"]: int(original[f"{m}_{b}"])
                     for m in METHODS for b in range(5)}
        checked = {}
        for m in METHODS:
            base = int(original[f"{m}_2"])
            for lag in LAGS:
                beam = r[f"{m}_{lag}_beam"]
                miss = int(r[f"{m}_{lag}_miss"])
                if (beam != old[sc, idx - lag][f"{m}_2_beam"] or miss not in (0, 1)
                        or available.get(beam, miss) != miss or checked.setdefault(beam, miss) != miss):
                    raise ValueError("Archived lagged beam or miss is inconsistent")
                hits = tallies.setdefault((sc, lag, m, pid), np.zeros(len(keys), dtype=int))
                hits += (1, int(r["fixed"]), base, miss, beam != original[f"{m}_2_beam"],
                         base and not miss, miss and not base)
    pass_rows = read_rows(RESULTS / "passes.csv")
    pkey = lambda r: (int(r["scenario"]), int(r["lag_rows"]), r["encoder"], int(r["pass_id"]))
    if len(pass_rows) != len(tallies) or {pkey(r) for r in pass_rows} != tallies.keys():
        raise ValueError("Pass keys differ")
    for r in pass_rows:
        if [int(r[k]) for k in keys] != tallies[pkey(r)].tolist():
            raise ValueError("Lag per-pass counts differ")
    summary = read_rows(RESULTS / "summary.csv")
    expected = {(s, lag, m) for s in range(3, 9) for lag in LAGS for m in METHODS}
    totals = {(int(r["scenario"]), int(r["lag_rows"]), r["encoder"]): r for r in summary}
    if expected != totals.keys() or len(expected) != len(summary):
        raise ValueError("Incomplete lag summary")
    protocol = json.loads((HERE / "protocol.json").read_text())
    for s in range(3, 9):
        groups = sorted({pid for sc, _, _, pid in tallies if sc == s})
        family = [(lag, m) for lag in LAGS[1:] for m in METHODS]
        deltas = [[tallies[s, lag, m, p][3] - tallies[s, lag, m, p][2] for lag, m in family] for p in groups]
        sizes = [tallies[s, 0, METHODS[0], p][0] for p in groups]
        limits = 100 * np.array(confidence_bands(sizes, deltas, protocol, s))
        for lag in LAGS:
            for m in METHODS:
                r = totals[s, lag, m]
                columns = ("common_n", *keys[1:])
                counted = np.sum([tallies[s, lag, m, p] for p in groups], axis=0)
                band = limits[:, family.index((lag, m))] if lag else np.zeros(3)
                if (int(r["passes"]) != len(groups) or [int(r[k]) for k in columns] != counted.tolist()
                        or int(r["original_n"]) != sum(sc == s for sc, _ in old)
                        or not np.array_equal(band, [float(r[k]) for k in (
                            "lag_minus_zero_pp", "simultaneous_low_pp", "simultaneous_high_pp")])):
                    raise ValueError("Recorded-order summary or interval differs")


if __name__ == "__main__":
    verify()
    print("Six recorded-order sensitivity cohorts, earlier commands, outcomes and intervals agree.")
