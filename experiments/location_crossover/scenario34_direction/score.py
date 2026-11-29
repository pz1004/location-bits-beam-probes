"""Score the committed two-bit direction encoder on the original Scenario 34 test sweeps."""

import argparse
import csv
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import scenario34_inputs as inputs
from ..intervals import confidence_bands
from ..pass_conditional_intervals import conditional_bands
from ..run import write_csv
from ..scenario34_freeze import DEFAULT_OUTPUT
from ..scenario34_score import DIRECTIONS
from ..transfer_32_33 import replay

CONTRASTS = ("new_minus_frozen", "new_minus_radio")
INTEGER_FIELDS = ("id", "pass_id", "gps_id", "lag_us", "segment", "old_beam", "code",
                  "new_beam", "radio_1", "radio_2")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_actions(run, parent, menu):
    updated = read_csv(run / "actions.csv")
    archived = read_csv(parent / "actions.csv")
    for row, old in zip(updated, archived, strict=True):
        for field in INTEGER_FIELDS:
            row[field] = int(row[field])
        if any(row[k] != int(old[k]) for k in ("id", "pass_id", "gps_id", "lag_us", "radio_1", "radio_2")):
            raise ValueError(f"Target or comparator differs at row {row['id']}")
        if row["power_path"] != old["power_path"] or row["direction"] != old["direction"]:
            raise ValueError(f"Target path or direction differs at row {row['id']}")
        if (row["direction"] not in DIRECTIONS or not 0 <= row["code"] < len(menu)
                or not 1 <= row["segment"] <= len(menu) or row["new_beam"] != menu[row["code"]]
                or row["old_beam"] != menu[row["segment"] - 1] or row["old_beam"] != int(old["learned"])):
            raise ValueError(f"Action is outside the frozen codebook at target {row['id']}")
    return updated


def measured_outcomes(actions, powers, archived, menu):
    out = []
    ratio = 10 ** (-replay.PROTOCOL["failure_threshold_db"] / 10)
    for row, p, old in zip(actions, powers, archived, strict=True):
        threshold = float(p.max()) * ratio
        new_power = float(p[row["new_beam"]])
        new = int(new_power < threshold)
        frozen = int(p[row["old_beam"]] < threshold)
        radio = int(max(p[row["radio_1"]], p[row["radio_2"]]) < threshold)
        no_hit = int(not np.any(p[menu] >= threshold))
        if (row["id"] != int(old["id"]) or row["old_beam"] != int(old["learned"])
                or frozen != int(old["learned_missed"]) or radio != int(old["radio_missed"])
                or (no_hit and not (new and frozen))):
            raise ValueError(f"Historical replay mismatch at target {row['id']}")
        out.append({**row, "new_power": new_power, "new_miss": new, "frozen_miss": frozen,
                    "radio_miss": radio, "no_menu_hit": no_hit})
    return out


def counts(rows):
    new = sum(r["new_miss"] for r in rows)
    old = sum(r["frozen_miss"] for r in rows)
    radio = sum(r["radio_miss"] for r in rows)
    recovered = [r for r in rows if r["frozen_miss"] and not r["new_miss"]]
    introduced = [r for r in rows if r["new_miss"] and not r["frozen_miss"]]
    radio_hit_recoveries = sum(not r["radio_miss"] for r in recovered)
    no_hit = sum(r["no_menu_hit"] for r in rows)
    originally_switchable = old - no_hit
    if new != old - len(recovered) + len(introduced) or len(recovered) > originally_switchable:
        raise ValueError("Recoveries and introduced errors do not reconcile")
    return {
        "scored": len(rows), "new_misses": new, "frozen_misses": old, "radio_misses": radio,
        "changed_beam": sum(r["new_beam"] != r["old_beam"] for r in rows),
        "originally_switchable": originally_switchable, "no_menu_hit": no_hit,
        "new_switchable_misses": new - no_hit, "recovered": len(recovered),
        "recovered_radio_succeeded": radio_hit_recoveries,
        "recovered_radio_failed": len(recovered) - radio_hit_recoveries,
        "originally_switchable_radio_succeeded": sum(
            r["frozen_miss"] and not r["no_menu_hit"] and not r["radio_miss"] for r in rows),
        "introduced": len(introduced),
        "introduced_radio_succeeded": sum(not r["radio_miss"] for r in introduced),
        "new_minus_frozen_count": new - old, "new_minus_radio_count": new - radio,
    }


def intervals(by_pass, rows):
    sizes = np.array([r["scored"] for r in by_pass])
    if len(sizes) != 8 or np.any(sizes == 0):
        raise ValueError("The eight original scored passes must all be represented")
    deltas = np.array([[r[k + "_count"] for k in CONTRASTS] for r in by_pass])
    point, lo, hi = confidence_bands(sizes, deltas, replay.PROTOCOL, scenario=34)
    nominal = {k: {"estimate_pp": float(100 * point[i]), "low_pp": float(100 * lo[i]),
                   "high_pp": float(100 * hi[i])} for i, k in enumerate(CONTRASTS)}

    # This helper uses "equal" as the label for the singleton comparator.
    actions = [dict(r, learned=r["new_beam"], equal=r["old_beam"]) for r in rows]
    misses = np.array([[r["new_miss"], r["frozen_miss"], r["radio_miss"]] for r in rows], dtype=bool)
    bounds = conditional_bands(actions, misses)
    conservative = {"new_minus_frozen": bounds["learned_minus_equal"],
                    "new_minus_radio": bounds["learned_minus_radio"]}
    equal_pass = 100 * (deltas / sizes[:, None]).mean(axis=0)
    return {"nominal_bootstrap": nominal, "conservative": conservative,
            "equal_pass_estimates_pp": dict(zip(CONTRASTS, equal_pass.tolist(), strict=True))}


def score(data, run, parent, expected):
    from .freeze import verify

    destination = run / "score"
    if destination.exists():
        raise FileExistsError(f"A completed score already exists in {destination}")
    verify(run, parent, expected)
    parent_commit = json.loads((parent / "freeze.json").read_text())
    for path, sha in json.loads((parent / "independent_check.json").read_text())["input_sha256"].items():
        if replay.digest(parent / path) != sha:
            raise ValueError(f"Original replay data changed: {path}")
    menu = parent_commit["models"]["learned"]["beams"]
    cohort = read_actions(run, parent, menu)
    retained, powers, audit = inputs.audit_and_load(data, cohort, "test",
        freeze_sha256=expected, freeze_path=run / "freeze.json")
    historic = json.loads((parent / "score/results.json").read_text())
    digest = hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest()
    if digest != historic["scored_powers_sha256_float64_le"] or len(retained) != historic["scored"]:
        raise ValueError("Native held-out powers differ from the original scored sweeps")
    rows = measured_outcomes(retained, powers, read_csv(parent / "score/target_outcomes.csv"), menu)
    by_pass = [dict(pass_id=p, **counts([r for r in rows if r["pass_id"] == p])) for p in inputs.TEST_PASS_IDS]
    by_direction = [dict(direction=d, **counts([r for r in rows if r["direction"] == d])) for d in DIRECTIONS]
    by_cell = [dict(segment=s, direction=d, **counts([
        r for r in rows if r["segment"] == s and r["direction"] == d]))
        for s in range(1, len(menu) + 1) for d in DIRECTIONS]
    total = counts(rows)
    if (total["frozen_misses"], total["radio_misses"], total["no_menu_hit"],
            total["originally_switchable_radio_succeeded"]) != (162, 75, 39, 106):
        raise ValueError("Original wrong choices or comparator risks differ from the published diagnostic")
    inference = intervals(by_pass, rows)
    decisions = {}
    for family in ("nominal_bootstrap", "conservative"):
        better = inference[family]["new_minus_frozen"]["high_pp"] < 0
        match = inference[family]["new_minus_radio"]["high_pp"] <= 0
        decisions[family] = {"beats_frozen": better, "matches_radio": match, "joint": better and match}
    result = {
        "score_utc": datetime.now(timezone.utc).isoformat(), "freeze_sha256": expected,
        "scored_powers_sha256_float64_le": digest, "eligible": len(cohort), "passes": len(by_pass),
        "index_audit": audit, "counts": total,
        "risk_pct": {m: 100 * total[m + "_misses"] / total["scored"] for m in ("new", "frozen", "radio")},
        **inference, "decisions": decisions,
    }
    with tempfile.TemporaryDirectory(dir=run) as temp:
        stage = Path(temp) / "score"
        stage.mkdir()
        for name, records in [("per_pass", by_pass), ("per_direction", by_direction),
                              ("per_cell", by_cell), ("target_outcomes", rows)]:
            write_csv(stage / f"{name}.csv", records)
        (stage / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        stage.rename(destination)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--parent", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data", type=Path, default=replay.DEFAULT_DATA)
    args = parser.parse_args()
    score(args.data, args.run, args.parent, args.freeze_sha256)
    print(args.run / "score/results.json")
