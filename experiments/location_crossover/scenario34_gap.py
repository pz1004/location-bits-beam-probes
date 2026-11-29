"""Attribute the frozen Scenario 34 learned-minus-radio gap on the original complete sweeps."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import scenario34_inputs as inputs
from .run import write_csv
from .scenario34_freeze import DEFAULT_OUTPUT, verify_commitment
from .scenario34_score import verify_actions
from .transfer_32_33 import replay

FREEZE_SHA = "dc9a9983a8150ee899995679c56a53dd5c0ef604f75d4c085ef143a12c44ab08"


def tally(rows):
    wrong = sum(r["wrong_choice"] for r in rows)
    uncovered = sum(r["no_learned_beam_succeeded"] for r in rows)
    wrong_radio_hit = sum(r["wrong_choice"] and not r["radio_missed"] for r in rows)
    uncovered_radio_hit = sum(r["no_learned_beam_succeeded"] and not r["radio_missed"] for r in rows)
    learned_hit_radio_miss = sum(r["radio_missed"] and not r["learned_missed"] for r in rows)
    learned = sum(r["learned_missed"] for r in rows)
    radio = sum(r["radio_missed"] for r in rows)
    net = wrong_radio_hit + uncovered_radio_hit - learned_hit_radio_miss
    if wrong + uncovered != learned or net != learned - radio:
        raise ValueError("Discordant counts do not reconcile")
    return {
        "sweeps": len(rows), "learned_misses": learned, "radio_misses": radio,
        "wrong_choice": wrong, "no_learned_beam_succeeded": uncovered,
        "wrong_choice_radio_succeeded": wrong_radio_hit,
        "no_learned_beam_succeeded_radio_succeeded": uncovered_radio_hit,
        "learned_succeeded_radio_missed": learned_hit_radio_miss,
        "both_missed": radio - learned_hit_radio_miss, "net_excess_misses": net,
        "within_group_gap_pp": 100 * net / len(rows) if rows else None,
    }


def analyze(data, run, out):
    frozen = verify_commitment(data, run, FREEZE_SHA)
    original = json.loads((run / "score/results.json").read_text())
    if original["freeze_sha256"] != FREEZE_SHA:
        raise ValueError("Unexpected scoring commitment")
    models = frozen["models"]
    windows, _ = inputs.gps_windows(data)
    heldout = [r for r in windows if r["pass_id"] in frozen["test_pass_ids"]]
    heldout = inputs.annotate_directions(data, heldout, models["projection"])
    actions = {a["id"]: a for a in verify_actions(run / "actions.csv", heldout, models)}
    rows, powers, _ = inputs.audit_and_load(data, heldout, "test", freeze_path=run / "freeze.json",
                                            freeze_sha256=FREEZE_SHA)
    if hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest() != original["scored_powers_sha256_float64_le"]:
        raise ValueError("Complete sweeps differ from the blind replay")
    with (run / "score/target_outcomes.csv").open(newline="") as stream:
        saved = list(csv.DictReader(stream))
    beam_menu = models["learned"]["beams"]
    position = replay.road_coordinates(rows, models["projection"])
    segments = np.searchsorted(models["learned"]["cuts"], position, side="right")
    ratio = 10 ** (-replay.PROTOCOL["failure_threshold_db"] / 10)
    diagnostics = []
    for r, p, segment, old in zip(rows, powers, segments, saved, strict=True):
        action = actions[r["id"]]
        assigned = beam_menu[segment]
        threshold = float(p.max()) * ratio
        hits = [b for b in beam_menu if p[b] >= threshold]
        learned_miss = int(assigned not in hits)
        radio_miss = int(max(p[action["radio_1"]], p[action["radio_2"]]) < threshold)
        if (r["id"] != int(old["id"]) or r["pass_id"] != int(old["pass_id"])
                or assigned != action["learned"] or assigned != int(old["learned"])
                or learned_miss != int(old["learned_missed"]) or radio_miss != int(old["radio_missed"])):
            raise ValueError(f"Published assignment or failure flags disagree at target {r['id']}")
        diagnostics.append({
            "target_id": r["id"], "pass_id": r["pass_id"], "gps_id": r["gps_id"],
            "learned_segment": int(segment) + 1, "assigned_beam": assigned,
            "successful_learned_beams": " ".join(map(str, hits)), "learned_missed": learned_miss,
            "radio_missed": radio_miss, "wrong_choice": int(learned_miss and bool(hits)),
            "no_learned_beam_succeeded": int(not hits),
        })

    # Include empty pass/segment cells explicitly. Their within-cell rate is undefined.
    counts = []
    for pid in [None, *frozen["test_pass_ids"]]:
        pass_rows = [r for r in diagnostics if pid is None or r["pass_id"] == pid]
        for segment in [None, *range(1, len(beam_menu) + 1)]:
            subset = [r for r in pass_rows if segment is None or r["learned_segment"] == segment]
            counts.append({
                "pass_id": pid if pid is not None else "all",
                "learned_segment": segment if segment is not None else "all",
                "assigned_beam": beam_menu[segment - 1] if segment is not None else None,
                **tally(subset),
            })
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "gap_counts.csv", counts)
    write_csv(out / "gap_sweeps.csv", diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=replay.DEFAULT_DATA)
    parser.add_argument("--run", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    analyze(args.data, args.run, args.output)
