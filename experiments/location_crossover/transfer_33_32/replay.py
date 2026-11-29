"""Run the reciprocal DeepSense replay. Call freeze, then score with the printed hash."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..intervals import confidence_bands
from ..run import write_csv
from ..transfer_32_33 import replay as forward
from ..transfer_32_33.clock_check import eligible_windows

HERE = Path(__file__).resolve().parent
RULES = json.loads((HERE / "protocol.json").read_text())
TRAIN, TEST = RULES["train"], RULES["test"]


def files_at_freeze(data):
    """Verify identical releases, code and alignment audits in both directions."""
    files = forward.locked_files(data)
    prior = forward.HERE / "results" / "freeze.json"
    for path, key in ((prior, "forward_freeze_sha256"), (forward.HERE / "protocol.json", "forward_protocol_sha256"),
                      (forward.HERE / "clock_audit.json", "clock_audit_sha256"),
                      (forward.HERE / "index_check.json", "index_check_sha256")):
        if forward.digest(path) != RULES[key]:
            raise ValueError(f"Unexpected hash for {path.name}")
    if files != json.loads(prior.read_text())["code_and_input_sha256"]:
        raise ValueError("Source code or input manifest differs from the forward run")
    return {**files, "reverse/protocol.json": forward.digest(HERE / "protocol.json"),
            "reverse/replay.py": forward.digest(Path(__file__))}


def gps_windows(data, scenario):
    windows, audit = eligible_windows(data, scenario)
    recorded = json.loads((forward.HERE / "clock_audit.json").read_text())
    if audit != recorded[str(scenario)]:
        raise ValueError(f"Clock or GPS eligibility changed in Scenario {scenario}")
    return windows


def common_cohort(data, scenario, windows):
    rows, powers = forward.scoreable_windows(data, scenario, windows)
    digest = hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest()
    if digest != RULES["cohort_sweep_sha256_float64_le"][str(scenario)]:
        raise ValueError(f"Complete measured sweeps changed in Scenario {scenario}")
    return rows, powers


def freeze(data, output):
    hashes = files_at_freeze(data)
    train = gps_windows(data, TRAIN)
    rows, powers = common_cohort(data, TRAIN, train)
    policies = forward.fit(rows, powers)
    targets = gps_windows(data, TEST)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "actions.csv", list(forward.actions(targets, policies)))
    forward.store_json(output / "freeze.json", {
        "freeze_utc": datetime.now(timezone.utc).isoformat(), "train": TRAIN, "test": TEST,
        "train_gps_eligible": len(train), "train_scored_for_fit": len(rows),
        "train_pass_ids": sorted({r["pass_id"] for r in rows}), "target_actions": len(targets),
        "beam_index_base": 0, "models": policies, "code_and_input_sha256": hashes,
        "action_sha256": forward.digest(output / "actions.csv"),
    })
    print("Freeze SHA-256", forward.digest(output / "freeze.json"))


def score(data, output, expected_hash):
    freeze_path = output / "freeze.json"
    if forward.digest(freeze_path) != expected_hash:
        raise ValueError("Provide the hash recorded before reverse scoring")
    if (output / "results.json").exists():
        raise FileExistsError("This run already has results")
    frozen = json.loads(freeze_path.read_text())
    action_file = output / "actions.csv"
    if (files_at_freeze(data) != frozen["code_and_input_sha256"]
            or forward.digest(action_file) != frozen["action_sha256"]):
        raise ValueError("Locked code, inputs or actions changed")
    targets = gps_windows(data, TEST)
    with action_file.open(newline="") as stream:
        plan = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if plan != list(forward.actions(targets, frozen["models"])):
        raise ValueError("Target action file differs from frozen policies")
    rows, powers = common_cohort(data, TEST, targets)
    by_id = {a["id"]: a for a in plan}
    chosen = [by_id[r["id"]] for r in rows]
    fields = ("radio_1", "radio_2", "equal", "learned")
    slots = [[a[field] for field in fields] for a in chosen]
    selected = np.take_along_axis(powers, np.asarray(slots), axis=1)
    probed = np.column_stack((selected[:, :2].max(axis=1), selected[:, 2:]))
    min_power = powers.max(axis=1) * 10 ** (-forward.PROTOCOL["failure_threshold_db"] / 10)
    misses = probed < min_power[:, None]

    ids, group, sizes = np.unique([r["pass_id"] for r in rows], return_inverse=True, return_counts=True)
    counts = np.zeros((len(ids), len(forward.METHODS)), dtype=np.int64)
    np.add.at(counts, group, misses)
    pass_rows = [{"pass_id": int(pid), "frames": int(n), **dict(zip(forward.METHODS, c.tolist(), strict=True))}
                 for pid, n, c in zip(ids, sizes, counts, strict=True)]
    write_csv(output / "pass_misses.csv", pass_rows)
    deltas = counts[:, [2]] - counts[:, :2]
    bands = np.asarray(confidence_bands(sizes, deltas, forward.PROTOCOL, scenario=TEST)).T * 100
    contrasts = {name: dict(zip(("diff_pp", "ci_low_pp", "ci_high_pp"), band, strict=True))
                 for name, band in zip(("learned_minus_radio", "learned_minus_equal"), bands, strict=True)}
    result = {
        "score_utc": datetime.now(timezone.utc).isoformat(), "freeze_sha256": expected_hash,
        "train": TRAIN, "test": TEST, "test_gps_eligible": len(targets), "scored": len(rows), "passes": len(ids),
        "scored_epoch_lead_us_min_median_max": np.percentile([r["lag_us"] for r in rows], [0, 50, 100]).tolist(),
        "misses": dict(zip(forward.METHODS, counts.sum(axis=0).tolist(), strict=True)),
        "failure_pct": dict(zip(forward.METHODS, (100 * counts.sum(axis=0) / len(rows)).tolist(), strict=True)),
        "simultaneous_95_percent": contrasts,
        "beats_equal": bool(bands[1, 2] < 0), "matches_radio": bool(bands[0, 2] <= 0),
    }
    forward.store_json(output / "results.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "score"))
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--data", type=Path, default=forward.DEFAULT_DATA)
    parser.add_argument("--freeze-sha256")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.data, args.output)
    else:
        score(args.data, args.output, args.freeze_sha256)
