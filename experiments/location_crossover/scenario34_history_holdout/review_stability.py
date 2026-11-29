"""Delete one training pass at a time from the frozen segment-4 bin-2 history fit."""

import hashlib
import json
from bisect import bisect_right
from collections import Counter

import numpy as np

from .. import scenario34_freeze as parent
from .. import scenario34_inputs as inputs
from ..scenario34_finer.run import successful_beams
from ..scenario34_finer.unknown_gap import indexed_rows
from ..scenario34_history import run as history
from ..transfer_32_33 import replay
from . import run as holdout


FREEZE_SHA256 = "780a6f83bb1239a504708eb4a7b89b78ecb04a6b62f4b71317846067c10c371e"


def history_command(action, rule):
    if int(action["n_prior_times"]) < 3:
        return rule["frozen"]
    split = rule["split"]
    if split is None:
        return rule["availability"]
    lower = float(action[split["feature"]]) < split["threshold_m"]
    return split["lower"] if lower else split["upper"]


def verify_stability(data):
    """Refit only the history split. The raw-RF training allowlist lasts for this process."""
    archive = holdout.HERE / "results"
    if replay.digest(archive / "freeze.json") != FREEZE_SHA256:
        raise ValueError("Held-out history freeze differs from the original commitment")
    frozen = json.loads((archive / "freeze.json").read_text())
    if (replay.digest(archive / "actions.csv") != frozen["actions_sha256"]
            or holdout.source_hashes() != frozen["source_sha256"]):
        raise ValueError("Committed history actions or fitter changed")
    inherited = parent.verify_commitment(data, holdout.PARENT, frozen["parent_sha256"])
    models = inherited["models"]
    if frozen["menu"] != models["learned"]["beams"]:
        raise ValueError("Fine GPS and parent menus disagree")

    windows, _ = inputs.gps_windows(data)
    train = [row for row in windows if row["pass_id"] in inputs.FIT_PASS_IDS]
    if parent.gps_digest(train) != inherited["fit_eligible_gps_sha256"]:
        raise ValueError("Training GPS cohort differs from the parent freeze")
    opened = parent.restrict_fit_power_reads(data, train)
    complete, powers, _ = inputs.audit_and_load(data, holdout.annotate(data, train, models), "fit")
    ids = np.asarray([row["id"] for row in complete], dtype="<i8")
    if (hashlib.sha256(ids.tobytes()).hexdigest() != inherited["training_complete_ids_sha256"]
            or hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest() != frozen["power_sha256"]
            or len(opened) != len(train)):
        raise ValueError("Training RF or target IDs differ from the original fit")

    cuts = frozen["fine_gps"]["cuts_road_coordinate"]
    original_beam = frozen["fine_gps"]["fine_commands"][1]["unknown"]
    bin_two = [row for row in holdout.unknown_s4(complete) if bisect_right(cuts, row["position"]) == 1]
    hits = {r["id"]: {beam: int(hit[beam]) for beam in (24, 40)}
            for r, hit in zip(complete, successful_beams(powers), strict=True)}
    training = [dict(r, hits=hits[r["id"]]) for r in history.add_features(data, bin_two, models["projection"])
                if r["n_prior_times"] >= 3]
    full_rule = history.fit_bin(training, original_beam)
    if full_rule != frozen["history_rules"][1]:
        raise ValueError("Full bin-2 refit differs from the archived rule")

    actions = list(indexed_rows(archive / "actions.csv").values())
    if len(actions) != frozen["eligible_subgroup"]:
        raise ValueError("Eligible action count differs from the freeze")
    for row in actions:
        rule = frozen["history_rules"][int(row["bin"]) - 1]
        if rule["frozen"] != int(row["frozen"]) or history_command(row, rule) != int(row["history"]):
            raise ValueError(f"Could not reproduce committed command for target {row['id']}")
    active = [r for r in actions if int(r["bin"]) == 2 and int(r["n_prior_times"]) >= 3]
    deletions = []
    split_counts = Counter()
    for omitted in full_rule["support_passes"]:
        remaining = [r for r in training if r["pass_id"] != omitted]
        rule = history.fit_bin(remaining, original_beam)
        split_counts[rule["split"]["feature"] if rule["split"] else "no_split"] += 1
        commands = [history_command(row, rule) for row in active]
        deletions.append({
            "omitted_training_pass": omitted,
            "omitted_eligible_training_sweeps": len(training) - len(remaining),
            "refitted_bin_2_rule": rule,
            "active_commands_different_from_full_history": sum(
                beam != int(row["history"]) for row, beam in zip(active, commands, strict=True)),
            "active_commands_different_from_fine_gps": sum(
                beam != int(row["frozen"]) for row, beam in zip(active, commands, strict=True)),
        })
    return {
        "training_rf_files_opened": len(opened),
        "complete_training_power_sha256_float64_le": frozen["power_sha256"],
        "full_bin_2_rule": full_rule,
        "held_out_gps_actions_verified": len(actions),
        "held_out_bin_2_actions_with_history": len(active),
        "full_history_switches_over_fine_gps": sum(int(r["history"]) != int(r["frozen"]) for r in actions),
        "refit_split_counts": dict(sorted(split_counts.items())),
        "training_pass_deletions": deletions,
    }
