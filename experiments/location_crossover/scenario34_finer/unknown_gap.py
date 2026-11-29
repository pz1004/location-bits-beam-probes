"""Decompose the forward GPS-minus-radio gap on unknown-sign sweeps in segment 4."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import scenario34_freeze as parent
from .. import scenario34_inputs as inputs
from ..run import write_csv
from ..scenario34_gap import tally
from .run import HERE, PARENT_SHA, replay, successful_beams


def indexed_rows(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {int(r["id"]): r for r in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Repeated target in {path}")
    return indexed


def decompose(data, archive):
    frozen = parent.verify_commitment(data, parent.DEFAULT_OUTPUT, PARENT_SHA)
    check = json.loads((archive / "independent_check.json").read_text())
    for name, digest in check["artifact_sha256"].items():
        if replay.digest(archive / name) != digest:
            raise ValueError(f"Forward pilot artifact changed: {name}")
    actions = indexed_rows(archive / "actions.csv")
    scores = indexed_rows(archive / "outcomes.csv")
    folds = {fold["validation_pass"]: fold for fold in
             map(json.loads, (archive / "folds.jsonl").read_text().splitlines())}
    menu = frozen["models"]["learned"]["beams"]
    windows, _ = inputs.gps_windows(data)
    development = [r for r in windows if r["pass_id"] in inputs.FIT_PASS_IDS]
    if parent.gps_digest(development) != frozen["fit_eligible_gps_sha256"]:
        raise ValueError("Development GPS rows differ from the parent archive")
    parent.restrict_fit_power_reads(data, development)
    complete, powers, _ = inputs.audit_and_load(data, development, "fit")
    id_sha = hashlib.sha256(np.array([r["id"] for r in complete], dtype="<i8").tobytes()).hexdigest()
    if (id_sha != frozen["training_complete_ids_sha256"] or
            hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest() != check["parent_complete_power_sha256"]):
        raise ValueError("Development RF cohort or powers differ from the pilot archive")
    if {r["id"] for r in complete if r["pass_id"] in folds} != scores.keys():
        raise ValueError("Forward-scored IDs differ from the complete validation cohort")

    diagnostics = []
    for row, hits in zip(complete, successful_beams(powers), strict=True):
        target = row["id"]
        if target not in scores:
            continue
        saved = scores[target]
        if saved["segment"] != "4" or saved["direction"] != "unknown":
            continue
        action = actions[target]
        if (any(saved[key] != value for key, value in action.items()) or
                any(int(action[key]) != row[key] for key in ("pass_id", "gps_id", "lag_us"))):
            raise ValueError(f"Target differs from committed action at {target}")
        fold = folds[row["pass_id"]]
        gps_bin = int(action["bin"])
        assigned = fold["fine_commands"][gps_bin - 1]["unknown"]
        pair = fold["radio_pair"]
        if (assigned != int(action["signed"]) or assigned != int(action["pooled"])
                or pair != [int(action["radio_1"]), int(action["radio_2"])] or assigned not in menu):
            raise ValueError(f"Command differs from committed fold at {target}")
        alternatives = [beam for beam in menu if hits[beam]]
        missed = int(not hits[assigned])
        radio_missed = int(not hits[pair].any())
        if (missed, missed, radio_missed) != tuple(int(saved[k]) for k in
                                                   ("signed_miss", "pooled_miss", "radio_miss")):
            raise ValueError(f"Recorded score differs at {target}")
        diagnostics.append({
            "target_id": target, "pass_id": row["pass_id"], "gps_id": row["gps_id"], "gps_bin": gps_bin,
            "assigned_beam": assigned, "radio_1": pair[0], "radio_2": pair[1],
            "successful_learned_beams": " ".join(map(str, alternatives)),
            "learned_missed": missed, "radio_missed": radio_missed,
            "wrong_choice": int(missed and bool(alternatives)), "no_learned_beam_succeeded": int(not alternatives),
        })
    total = tally(diagnostics)
    if (total["sweeps"], total["learned_misses"], total["radio_misses"]) != (556, 239, 123):
        raise ValueError("Diagnostic does not reproduce the published unknown-sign cohort")

    counts = []
    for pid in [None, *folds]:
        pass_rows = [r for r in diagnostics if pid is None or r["pass_id"] == pid]
        for gps_bin in [None, 1, 2, 3, 4]:
            group = [r for r in pass_rows if gps_bin is None or r["gps_bin"] == gps_bin]
            counts.append({"pass_id": pid or "all", "gps_bin": gps_bin or "all", **tally(group)})
    return diagnostics, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=replay.DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sweeps, counts = decompose(args.data, HERE / "results")
    args.output.mkdir(exist_ok=True, parents=True)
    write_csv(args.output / "unknown_gap_sweeps.csv", sweeps)
    write_csv(args.output / "unknown_gap_counts.csv", counts)
