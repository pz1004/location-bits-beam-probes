"""Score the committed Scenario 34 GPS-only actions on passes 28 through 35."""

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .intervals import confidence_bands
from .pass_conditional_intervals import conditional_bands
from .transfer_32_33 import replay as forward
from .transfer_asymmetry.analyze import missed

HERE = Path(__file__).resolve().parent
METHODS = ("learned", "equal", "radio")
COMPARISONS = ("learned_minus_equal", "learned_minus_radio")
DIRECTIONS = ("increasing", "decreasing", "unknown")
TARGET_FIELDS = ("id", "pass_id", "gps_id", "lag_us", "direction", "power_path", "learned", "equal",
                 "radio_1", "radio_2", "oracle_power", "learned_power", "equal_power", "radio_power",
                 "learned_missed", "equal_missed", "radio_missed")


def decisions(bands):
    beats_equal = bands["learned_minus_equal"]["high_pp"] < 0
    matches_radio = bands["learned_minus_radio"]["high_pp"] <= 0
    return {"beats_equal": beats_equal, "matches_radio": matches_radio, "joint": beats_equal and matches_radio}


def pass_results(pass_ids, inventory, gps_audit, actions, failures):
    pass_rows = []
    for pid in pass_ids:
        indices = [i for i, a in enumerate(actions) if a["pass_id"] == pid]
        total = len(indices)
        counts = failures[indices].sum(axis=0)
        directions = Counter(actions[i]["direction"] for i in indices)
        gps = gps_audit["by_pass"][str(pid)]
        native_rows = inventory["by_pass"][str(pid)]["native_samples"]
        record = {"pass_id": pid, "native_rows": native_rows, "challenge_targets": gps["challenge"],
                  "gps_excluded": gps["challenge"] - gps["eligible"], "gps_eligible": gps["eligible"],
                  "rf_excluded": gps["eligible"] - total, "scored": total}
        record.update({name: int(count) for name, count in zip(METHODS, counts, strict=True)})
        for name, count in zip(COMPARISONS, counts[0] - counts[1:], strict=True):
            record[name + "_count"] = int(count)
            record[name + "_pp"] = 100 * int(count) / total if total else None
        record.update({direction: directions[direction] for direction in DIRECTIONS})
        pass_rows.append(record)
    return pass_rows


def comparisons(pass_rows, actions, failures):
    represented = [row for row in pass_rows if row["scored"]]
    if not represented:
        return {"status": "no scoreable targets", "nominal_bootstrap": None, "conservative": None}
    sizes = np.array([row["scored"] for row in represented])
    deltas = np.array([[row[name + "_count"] for name in COMPARISONS] for row in represented])
    estimate, low, high = confidence_bands(sizes, deltas, forward.PROTOCOL, scenario=34)
    bootstrap = {
        name: {"estimate_pp": float(100 * estimate[i]), "low_pp": float(100 * low[i]),
               "high_pp": float(100 * high[i])}
        for i, name in enumerate(COMPARISONS)
    }
    informative = len(represented) == 8
    conservative = conditional_bands(actions, failures) if informative else bootstrap
    for name in COMPARISONS:
        if not np.isclose(bootstrap[name]["estimate_pp"], conservative[name]["estimate_pp"], rtol=0, atol=1e-12):
            raise ValueError("Interval point estimates disagree")

    loo = {}
    for row in pass_rows:
        remaining = int(sizes.sum()) - row["scored"]
        loo[str(row["pass_id"])] = {
            name: 100 * int(deltas[:, i].sum() - row[name + "_count"]) / remaining if remaining else None
            for i, name in enumerate(COMPARISONS)
        }
    equal_pass = 100 * (deltas / sizes[:, None]).mean(axis=0)
    return {
        "status": "eight represented passes" if informative else "descriptive; fewer than eight represented passes",
        "nominal_bootstrap": bootstrap, "conservative": conservative,
        "nominal_decisions": decisions(bootstrap) if informative else None,
        "conservative_decisions": decisions(conservative) if informative else None,
        "equal_pass_estimates_pp": dict(zip(COMPARISONS, equal_pass.tolist(), strict=True)),
        "leave_one_pass_out_estimates_pp": loo,
    }


def target_outcomes(actions, powers, failures):
    for action, power, misses in zip(actions, powers, failures, strict=True):
        selected = [power[action["learned"]], power[action["equal"]],
                    max(power[action["radio_1"]], power[action["radio_2"]])]
        row = {key: action[key] for key in TARGET_FIELDS[:10]}
        row["oracle_power"] = float(power.max())
        for method, value, miss in zip(METHODS, selected, misses, strict=True):
            row[method + "_power"] = float(value)
            row[method + "_missed"] = int(miss)
        yield row


def verify_actions(path, windows, models):
    with path.open(newline="") as stream:
        saved = list(csv.DictReader(stream))
    expected = list(forward.actions(windows, models))
    for action, window, record in zip(expected, windows, saved, strict=True):
        for key, value in action.items():
            if value != int(record[key]):
                raise ValueError(f"Committed {key} disagrees with replay at target {action['id']}")
        for key in ("power_path", "direction"):
            if record[key] != window[key]:
                raise ValueError(f"Committed {key} disagrees with GPS window at target {action['id']}")
            action[key] = window[key]
        if action["direction"] not in DIRECTIONS:
            raise ValueError("Unexpected direction")
    return expected


def save_csv(path, fields, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(data, output, freeze_sha256):
    from .scenario34_freeze import verify_commitment
    from .scenario34_inputs import TEST_PASS_IDS, annotate_directions, audit_and_load, gps_windows

    destination = output / "score"
    if destination.exists():
        raise FileExistsError(f"A score already exists in {destination}")
    frozen = verify_commitment(data, output, freeze_sha256)
    windows, gps_audit = gps_windows(data)
    windows = [row for row in windows if row["pass_id"] in TEST_PASS_IDS]
    windows = annotate_directions(data, windows, frozen["models"]["projection"])
    actions = verify_actions(output / "actions.csv", windows, frozen["models"])
    rows, powers, index_audit = audit_and_load(data, windows, "test", freeze_sha256=freeze_sha256,
                                              freeze_path=output / "freeze.json")
    by_id = {action["id"]: action for action in actions}
    chosen = [by_id[row["id"]] for row in rows]
    failures = missed(powers, chosen) if rows else np.empty((0, 3), dtype=bool)
    inventory = json.loads((HERE / "scenario34_inventory.json").read_text())
    pass_rows = pass_results(TEST_PASS_IDS, inventory, gps_audit, chosen, failures)
    counts = failures.sum(axis=0)
    result = {
        "score_utc": datetime.now(timezone.utc).isoformat(), "freeze_sha256": freeze_sha256,
        "scored_powers_sha256_float64_le": hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest(),
        "heldout_index_audit": index_audit,
        "native_rows": sum(p["native_rows"] for p in pass_rows),
        "challenge_targets": sum(p["challenge_targets"] for p in pass_rows),
        "gps_eligible": len(windows), "rf_excluded": len(windows) - len(chosen), "scored": len(chosen),
        "represented_passes": sum(p["scored"] > 0 for p in pass_rows),
        "scored_lead_us_min_median_max": np.percentile([a["lag_us"] for a in chosen], [0, 50, 100]).tolist()
            if chosen else None,
        "scored_direction_counts": {name: sum(p[name] for p in pass_rows) for name in DIRECTIONS},
        "failures": dict(zip(METHODS, counts.tolist(), strict=True)),
        "risk_pct": {name: 100 * int(count) / len(chosen) if chosen else None
                     for name, count in zip(METHODS, counts, strict=True)},
        **comparisons(pass_rows, chosen, failures),
    }
    with tempfile.TemporaryDirectory(dir=output, prefix="score-work-") as work:
        staging = Path(work) / "score"
        staging.mkdir()
        save_csv(staging / "pass_misses.csv", pass_rows[0].keys(), pass_rows)
        save_csv(staging / "target_outcomes.csv", TARGET_FIELDS, target_outcomes(chosen, powers, failures))
        (staging / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        staging.rename(destination)
    print(destination / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=forward.DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True, help="Directory containing freeze.json and actions.csv")
    parser.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    score(args.data, args.output, args.freeze_sha256)
