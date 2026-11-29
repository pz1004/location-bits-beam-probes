"""Register, fit and commit a two-bit direction-aware encoder on the Scenario 34 parent split."""

import argparse
import csv
import fcntl
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import scenario34_freeze as parent_run
from .. import scenario34_inputs as inputs
from ..run import write_csv
from ..transfer_32_33 import replay

HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE / "results"
PARENT_SHA = "dc9a9983a8150ee899995679c56a53dd5c0ef604f75d4c085ef143a12c44ab08"
DIRECTIONS = ("increasing", "decreasing", "unknown")


def source_hashes():
    return {f: replay.digest(HERE / f) for f in ("protocol.json", "freeze.py", "score.py")}


def register(data, run, parent):
    parent_run.verify_commitment(data, parent, PARENT_SHA)
    run.mkdir(parents=True, exist_ok=True)
    record = {"utc": datetime.now(timezone.utc).isoformat(), "parent_freeze_sha256": PARENT_SHA,
              "source_sha256": source_hashes(), "protocol": json.loads((HERE / "protocol.json").read_text())}
    replay.store_json(run / "registration.json", record)
    return replay.digest(run / "registration.json")


def road_segments(rows, models):
    position = replay.road_coordinates(rows, models["projection"])
    return np.searchsorted(models["learned"]["cuts"], position, side="right")


def fit_cells(rows, powers, models):
    menu = models["learned"]["beams"]
    segments = road_segments(rows, models)
    directions = np.asarray([r["direction"] for r in rows])
    threshold = powers.max(axis=1, keepdims=True) * 10 ** (-replay.PROTOCOL["failure_threshold_db"] / 10)
    hits = powers[:, menu] >= threshold
    cells = []
    for segment, original_beam in enumerate(menu):
        pooled = hits[segments == segment].sum(axis=0)
        if pooled[segment] != pooled.max():
            raise ValueError("The position-only training optimum disagrees with the parent assignment")
        for direction in DIRECTIONS:
            group = (segments == segment) & (directions == direction)
            counts = hits[group].sum(axis=0)
            code = segment
            if direction != "unknown" and counts[segment] < counts.max():
                code = int(counts.argmax())
            cells.append({"segment": segment + 1, "direction": direction, "old_beam": original_beam,
                          "code": code, "new_beam": menu[code], "training_sweeps": int(group.sum()),
                          "training_hits_in_menu_order": counts.tolist()})
    return cells


def freeze(data, run, parent, registration_sha):
    path = run / "registration.json"
    with path.open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not registration_sha or replay.digest(path) != registration_sha:
            raise ValueError("Registration digest mismatch")
        if json.load(lock)["source_sha256"] != source_hashes():
            raise ValueError("Direction analysis source changed after registration")
        if (run / "freeze.json").exists():
            raise FileExistsError("Policies are already committed in this directory")
        old = parent_run.verify_commitment(data, parent, PARENT_SHA)
        models = old["models"]
        menu = models["learned"]["beams"]
        if len(menu) != len(set(menu)) or len(menu) != 4:
            raise ValueError("Expected four distinct frozen learned beams")
        windows, _ = inputs.gps_windows(data)
        train = [r for r in windows if r["pass_id"] in inputs.FIT_PASS_IDS]
        test = [r for r in windows if r["pass_id"] in inputs.TEST_PASS_IDS]
        if (parent_run.gps_digest(train) != old["fit_eligible_gps_sha256"] or
                parent_run.gps_digest(test) != old["test_eligible_gps_sha256"]):
            raise ValueError("GPS inputs differ from the original freeze")
        accessed = parent_run.restrict_fit_power_reads(data, train)
        complete, powers, _ = inputs.audit_and_load(data, train, "fit")
        power_sha = hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest()
        id_sha = hashlib.sha256(np.array([r["id"] for r in complete], dtype="<i8").tobytes()).hexdigest()
        if (power_sha != old["training_complete_power_sha256_float64_le"] or
                id_sha != old["training_complete_ids_sha256"] or len(accessed) != len(train)):
            raise ValueError("Training RF or its cohort differs from the original freeze")
        train_rows = inputs.annotate_directions(data, complete, models["projection"])
        cells = fit_cells(train_rows, powers, models)
        lookup = {(c["segment"], c["direction"]): c["code"] for c in cells}
        test = inputs.annotate_directions(data, test, models["projection"])
        actions = []
        with (parent / "actions.csv").open(newline="") as stream:
            for row, seg, baseline in zip(test, road_segments(test, models), csv.DictReader(stream), strict=True):
                seg = int(seg)
                if (row["id"] != int(baseline["id"]) or row["gps_id"] != int(baseline["gps_id"])
                        or row["direction"] != baseline["direction"] or menu[seg] != int(baseline["learned"])):
                    raise ValueError("Target segment, direction, or parent action changed")
                code = lookup[seg + 1, row["direction"]]
                actions.append({k: row[k] for k in ("id", "pass_id", "gps_id", "lag_us", "power_path", "direction")})
                actions[-1].update({"segment": seg + 1, "old_beam": menu[seg], "code": code,
                                    "new_beam": menu[code], "radio_1": models["radio_pair"][0],
                                    "radio_2": models["radio_pair"][1]})
        with tempfile.TemporaryDirectory(dir=run) as tmp:
            staging = Path(tmp)
            write_csv(staging / "actions.csv", actions)
            record = {"utc": datetime.now(timezone.utc).isoformat(), "parent_freeze_sha256": PARENT_SHA,
                      "registration_sha256": registration_sha, "source_sha256": source_hashes(),
                      "action_sha256": replay.digest(staging / "actions.csv"), "menu": menu, "cells": cells,
                      "training_passes": old["fit_pass_ids"], "heldout_passes": old["test_pass_ids"],
                      "complete_training_sweeps": len(complete), "training_power_sha256": power_sha,
                      "test_actions": len(actions)}
            replay.store_json(staging / "freeze.json", record)
            (staging / "actions.csv").replace(run / "actions.csv")
            (staging / "freeze.json").replace(run / "freeze.json")
    return replay.digest(run / "freeze.json")


def verify(run, parent, expected):
    if not expected or replay.digest(run / "freeze.json") != expected:
        raise ValueError("Provide the pre-score direction policy commitment")
    record = json.loads((run / "freeze.json").read_text())
    inherited = json.loads((parent / "freeze.json").read_text())
    if (record["registration_sha256"] != replay.digest(run / "registration.json")
            or record["source_sha256"] != source_hashes()
            or record["action_sha256"] != replay.digest(run / "actions.csv")
            or record["parent_freeze_sha256"] != PARENT_SHA or replay.digest(parent / "freeze.json") != PARENT_SHA
            or inherited["code_sha256"] != parent_run.hashes()
            or inherited["action_sha256"] != replay.digest(parent / "actions.csv")):
        raise ValueError("Protocol, actions, scoring code or parent freeze differs")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "freeze"))
    parser.add_argument("--data", type=Path, default=replay.DEFAULT_DATA)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--parent", type=Path, default=parent_run.DEFAULT_OUTPUT)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    if args.phase == "register":
        print(register(args.data, args.run, args.parent))
    else:
        print(freeze(args.data, args.run, args.parent, args.registration_sha256))
