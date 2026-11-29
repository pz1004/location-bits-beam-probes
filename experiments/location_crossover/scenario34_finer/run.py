"""Replay segment-4 GPS refinement one pass ahead on the original 23 development passes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baselines.location_bits import best_shortlists
from .. import scenario34_freeze as parent
from .. import scenario34_inputs as inputs
from ..run import write_csv
from ..scenario34_direction.freeze import PARENT_SHA
from ..transfer_32_33 import replay
from .summarize import summarize

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "protocol.json").read_text())
PROTOCOL_SHA = "576ab3f1c7b07ef44f23b46f3c6cce78ef9a7adf3a680bac409b9ef41fc6dab8"
POLICIES = ("signed", "pooled", "coarse_signed", "coarse_pooled")
SIGNS = ("increasing", "decreasing", "unknown")


def successful_beams(powers):
    ratio = 10 ** (-replay.PROTOCOL["failure_threshold_db"] / 10)
    return powers >= powers.max(axis=1, keepdims=True) * ratio


def fit_table(history, hits, menu, cuts):
    """Estimate shared unknown, pooled-known and sign-specific commands using past RF."""
    in_segment = np.array([r["segment"] == 4 for r in history])
    passes = np.array([r["pass_id"] for r in history])[in_segment]
    position = [r["position"] for r in history if r["segment"] == 4]
    signs = np.array([r["direction"] for r in history if r["segment"] == 4])
    bins = np.searchsorted(cuts, position, side="right")
    menu_hits = hits[in_segment][:, menu]

    def choose(group, fallback):
        if np.unique(passes[group]).size < SPEC["minimum_training_passes_per_cell"]:
            return fallback
        counts = menu_hits[group].sum(axis=0)
        if counts[-1] == counts.max():
            return menu[-1]
        return menu[int(counts.argmax())]

    known = signs != "unknown"
    pooled_parent = choose(known, menu[-1])
    unknown_parent = choose(~known, menu[-1])
    table = []
    for idx in range(len(cuts) + 1):
        local = bins == idx
        pooled = choose(local & known, pooled_parent)
        commands = {sign: choose(local & (signs == sign), pooled) for sign in SIGNS[:2]}
        commands.update(pooled=pooled, unknown=choose(local & ~known, unknown_parent))
        table.append(commands)
    return table


def predict(history, powers, eligible_history, targets, models):
    menu = models["learned"]["beams"]
    coordinates = [r["position"] for r in eligible_history if r["segment"] == 4]
    cuts = np.unique(np.quantile(coordinates, SPEC["quantiles"], method="linear")) if coordinates else []
    hits = successful_beams(powers)
    _, pair = best_shortlists(hits)
    pair = [int(b) for b in pair]
    fine = fit_table(history, hits, menu, cuts)
    coarse = fit_table(history, hits, menu, [])[0]
    actions = []
    for row in targets:
        s, sign = row["segment"], row["direction"]
        idx = int(np.searchsorted(cuts, row["position"], side="right")) if s == 4 else -1
        if s == 4:
            pooled_state = "unknown" if sign == "unknown" else "pooled"
            commands = [fine[idx][sign], fine[idx][pooled_state], coarse[sign], coarse[pooled_state]]
        else:
            commands = [menu[s - 1]] * len(POLICIES)
        actions.append({k: row[k] for k in ("id", "pass_id", "gps_id", "lag_us", "segment", "direction")})
        actions[-1].update(bin=idx + 1, **dict(zip(POLICIES, commands, strict=True)),
                           radio_1=pair[0], radio_2=pair[1])
    model = {"cuts_road_coordinate": list(cuts), "fine_commands": fine, "coarse_commands": coarse,
             "radio_pair": pair}
    return actions, model


def score_actions(actions, retained, powers, archived_pair):
    committed = {r["id"]: r for r in actions}
    scored = []
    for row, hits in zip(retained, successful_beams(powers), strict=True):
        action = committed[row["id"]]
        misses = {key + "_miss": int(not hits[action[key]]) for key in POLICIES}
        misses["radio_miss"] = int(not (hits[action["radio_1"]] or hits[action["radio_2"]]))
        misses["fixed_radio_miss"] = int(not hits[archived_pair].any())
        scored.append({**action, **misses})
    return scored


def replay_pilot(data, stage):
    if replay.digest(HERE / "protocol.json") != PROTOCOL_SHA:
        raise ValueError("The pilot protocol differs from the pre-run specification")
    frozen = parent.verify_commitment(data, parent.DEFAULT_OUTPUT, PARENT_SHA)
    windows, _ = inputs.gps_windows(data)
    passes = list(inputs.FIT_PASS_IDS)
    targets = [r for r in windows if r["pass_id"] in passes]
    if parent.gps_digest(targets) != frozen["fit_eligible_gps_sha256"]:
        raise ValueError("Earlier GPS cohort differs from the parent fit")
    opened = parent.restrict_fit_power_reads(data, targets)
    models = frozen["models"]
    targets = inputs.annotate_directions(data, targets, models["projection"])
    coords = replay.road_coordinates(targets, models["projection"])
    segments = np.searchsorted(models["learned"]["cuts"], coords, side="right") + 1
    for row, pos, segment in zip(targets, coords, segments, strict=True):
        row.update(position=float(pos), segment=int(segment))
    if list(dict.fromkeys(r["pass_id"] for r in targets)) != passes:
        raise ValueError("GPS rows do not follow the original chronological passes")
    warmup = SPEC["warmup_passes"]
    eligible_past = [r for r in targets if r["pass_id"] in passes[:warmup]]
    history, powers, _ = inputs.audit_and_load(data, eligible_past, "fit")
    warmup_counts = {"gps_eligible": len(eligible_past), "complete": len(history)}
    outcomes = []
    writer = None
    with (stage / "actions.csv").open("x", newline="") as action_log, (stage / "folds.jsonl").open("x") as fold_log:
        for n in range(warmup, len(passes)):
            next_pass = passes[n]
            current = [r for r in targets if r["pass_id"] == next_pass]
            if max(r["id"] for r in eligible_past) >= min(r["id"] for r in current):
                raise ValueError("A fitted pass overlaps the predicted pass")
            actions, model = predict(history, powers, eligible_past, current, models)
            if writer is None:
                writer = csv.DictWriter(action_log, fieldnames=actions[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(actions)
            action_log.flush()
            record = {"validation_pass": next_pass, "training_passes": passes[:n],
                      "eligible_history": len(eligible_past), "complete_history": len(history),
                      "predictions": len(actions), "action_log_sha256_to_date": replay.digest(stage / "actions.csv"),
                      **model}
            fold_log.write(json.dumps(record, allow_nan=False) + "\n")
            fold_log.flush()
            # This pass's eligible commands and training-only parameters are on disk before its RF read.
            retained, current_powers, _ = inputs.audit_and_load(data, current, "fit")
            outcomes.extend(score_actions(actions, retained, current_powers, models["radio_pair"]))
            history.extend(retained)
            powers = np.concatenate((powers, current_powers))
            eligible_past.extend(current)

    id_sha = hashlib.sha256(np.array([r["id"] for r in history], dtype="<i8").tobytes()).hexdigest()
    power_sha = hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest()
    if (id_sha != frozen["training_complete_ids_sha256"]
            or power_sha != frozen["training_complete_power_sha256_float64_le"] or len(opened) != len(targets)):
        raise ValueError("RF reads, cohort order or powers differ from the parent 23-pass archive")
    write_csv(stage / "outcomes.csv", outcomes)
    summary = summarize(outcomes)
    summary["audit"] = {"protocol_sha256": PROTOCOL_SHA, "parent_freeze_sha256": PARENT_SHA,
                        "complete_ids_sha256": id_sha, "complete_power_sha256": power_sha,
                        "rf_paths_opened": len(opened), "warmup": warmup_counts,
                        "validation_gps_eligible": len(targets) - warmup_counts["gps_eligible"],
                        "validation_complete": len(outcomes), "fixed_radio_pair": models["radio_pair"],
                        "source_sha256": {f: replay.digest(HERE / f) for f in ("run.py", "summarize.py")}}
    replay.store_json(stage / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=replay.DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Select a fresh output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        replay_pilot(args.data, stage)
        stage.rename(args.output)
