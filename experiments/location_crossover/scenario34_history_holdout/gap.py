"""Account for history-minus-radio misses on the frozen segment-4 holdout."""

import argparse
import csv
import json
from pathlib import Path

from .. import scenario34_inputs as inputs
from ..run import write_csv
from ..scenario34_finer.run import successful_beams
from ..scenario34_finer.unknown_gap import indexed_rows
from ..transfer_32_33 import replay
from .run import HERE, PARENT

PAIR = {24, 40}
MISS_TYPES = ("wrong_24_40", "outside_pair_choice_pair_hit", "only_27_36_hit", "four_beam_miss")


def classify(beam, hits):
    if beam in hits:
        return "success"
    if hits & PAIR:
        return "wrong_24_40" if beam in PAIR else "outside_pair_choice_pair_hit"
    return "only_27_36_hit" if hits else "four_beam_miss"


def count(group):
    n = len(group)
    history_misses = sum(r["history_miss"] for r in group)
    radio_misses = sum(r["radio_miss"] for r in group)
    radio_wins = [r for r in group if r["history_miss"] and not r["radio_miss"]]
    history_wins = sum(r["radio_miss"] and not r["history_miss"] for r in group)
    gross = {kind: sum(r["history_outcome"] == kind for r in group) for kind in MISS_TYPES}
    discordant = {f"radio_win_{kind}": sum(r["history_outcome"] == kind for r in radio_wins) for kind in MISS_TYPES}
    net = history_misses - radio_misses
    if sum(gross.values()) != history_misses or sum(discordant.values()) - history_wins != net:
        raise ValueError("Miss categories do not reconcile to the paired outcomes")
    return {"sweeps": n, "history_misses": history_misses, "radio_misses": radio_misses, **gross, **discordant,
            "history_wins": history_wins, "both_miss": radio_misses - history_wins,
            "both_hit": n - history_misses - history_wins, "net_excess": net}


def analyze(data):
    run = HERE / "results"
    digests = json.loads((run / "independent_check.json").read_text())["checked_sha256"]
    for filename, expected in digests.items():
        if replay.digest(run / filename) != expected:
            raise ValueError(f"Archived pilot input has changed: {filename}")
    freeze_path = run / "freeze.json"
    frozen = json.loads(freeze_path.read_text())
    menu = frozen["menu"]
    if set(menu) != PAIR | {27, 36}:
        raise ValueError("Unexpected four-beam menu")
    stored = indexed_rows(run / "score/outcomes.csv")
    actions = list(indexed_rows(run / "actions.csv").values())
    for r in actions:
        for key in ("id", "pass_id", "gps_id", "bin", "history", "radio_1", "radio_2", "n_prior_times"):
            r[key] = int(r[key])
    rows, powers, _ = inputs.audit_and_load(data, actions, "test", freeze_path=freeze_path,
                                             freeze_sha256=digests["freeze.json"])
    if len(rows) != 267 or {r["id"] for r in rows} != stored.keys():
        raise ValueError("RF cohort differs from the frozen holdout score")
    with (PARENT / "gap_sweeps.csv").open(newline="") as stream:
        masks = {int(r["target_id"]): set(map(int, r["successful_learned_beams"].split())) for r in csv.DictReader(stream)}
    sweeps = []
    for row, hit in zip(rows, successful_beams(powers), strict=True):
        target, beam = row["id"], row["history"]
        saved = stored[target]
        if any(str(val) != saved[key] for key, val in row.items()):
            raise ValueError(f"Scored action differs from the frozen action at {target}")
        hits = {b for b in menu if hit[b]}
        outcome = classify(beam, hits)
        history_miss = int(outcome != "success")
        radio_miss = int(not (hit[row["radio_1"]] or hit[row["radio_2"]]))
        if hits != masks[target] or (history_miss, radio_miss) != (int(saved["history_miss"]), int(saved["radio_miss"])):
            raise ValueError(f"Native RF disagrees with the archived menu or paired outcome at {target}")
        split = frozen["history_rules"][row["bin"] - 1]["split"]
        sweeps.append({"id": target, "pass_id": row["pass_id"], "gps_id": row["gps_id"], "gps_bin": row["bin"],
                       "history_beam": beam, "radio_1": row["radio_1"], "radio_2": row["radio_2"],
                       "has_fitted_split": int(split is not None), "n_prior_times": row["n_prior_times"],
                       "successful_menu_beams": " ".join(str(b) for b in menu if b in hits),
                       "history_outcome": outcome, "history_miss": history_miss, "radio_miss": radio_miss})
    counts = []
    for pid in ["all", *frozen["test_passes"]]:
        pass_rows = [r for r in sweeps if pid == "all" or r["pass_id"] == pid]
        for b in ["all", *range(1, 1 + len(frozen["history_rules"]))]:
            group = [r for r in pass_rows if b == "all" or r["gps_bin"] == b]
            counts.append({"pass_id": pid, "gps_bin": b, **count(group)})
    return sweeps, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=replay.DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sweeps, counts = analyze(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "gap_sweeps.csv", sweeps)
    write_csv(args.output / "gap_counts.csv", counts)
