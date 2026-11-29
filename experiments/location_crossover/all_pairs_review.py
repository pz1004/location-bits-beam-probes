"""Post hoc comparison of frozen two-bit encoders with all fixed pairs on the scored sweeps."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from baselines.location_bits import DEFAULT_DATA, load_array, road_position
from . import scenario34_inputs
from .run import HERE, METHODS, write_csv
from .scenario34_freeze import DEFAULT_OUTPUT, verify_commitment
from .scenario34_gap import FREEZE_SHA
from .transfer_32_33 import replay


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def beam_misses(power):
    if (power.ndim != 2 or power.shape[1] != 64 or not np.isfinite(power).all()
            or np.any(power < 0) or np.any(power.max(axis=1) <= 0)):
        raise ValueError("Expected complete 64-beam sweeps with a positive peak")
    return power < power.max(axis=1, keepdims=True) * 10 ** (-3 / 10)


def summarize(scenario, passes, misses, encoder_misses):
    first, second = np.triu_indices(64, k=1)
    # A fixed pair misses only when both of its members miss on the same sweep.
    counts = (misses[:, first] & misses[:, second]).sum(axis=0)
    minimum = int(counts.min())
    best = counts == minimum
    row = {
        "scenario": scenario, "passes": len(np.unique(passes)), "sweeps": len(misses),
        "pairs_evaluated": len(counts), "min_pair_misses": minimum,
        "best_pairs_zero_based": " ".join(f"({a},{b})" for a, b in zip(first[best], second[best])),
    }
    for method in METHODS:
        total = int(encoder_misses[method].sum())
        row[f"{method}_misses"] = total
        row[f"min_pair_minus_{method}_misses"] = minimum - total
    return row


def same_epoch(data, scenario, policy, pass_rows):
    sequence = load_array(data, scenario, "seq_index").astype(int)
    train = np.isin(sequence, policy["train_pass_ids"])
    test = np.isin(sequence, policy["test_pass_ids"])
    if not np.array_equal(~train, test):
        raise ValueError(f"Unrecognized train/test split in Scenario {scenario}")
    passes = sequence[test]
    if policy["test_pass_ids"] != [int(r["pass_id"]) for r in pass_rows]:
        raise ValueError(f"Archived pass IDs differ in Scenario {scenario}")
    misses = beam_misses(load_array(data, scenario, "unit1_pwr_60ghz")[test])
    position = road_position(load_array(data, scenario, "unit2_loc"), train)[test]
    encoder_misses = {}
    for method in METHODS:
        model, = (m for m in policy[method] if m["bits"] == 2)
        bins = np.searchsorted(model["cuts"], position, side="right")
        commands = np.array(model["beams_zero_based"])[bins]
        encoder_misses[method] = misses[np.arange(len(passes)), commands]
    for row in pass_rows:
        selected = passes == int(row["pass_id"])
        if selected.sum() != int(row["frames"]) or any(
                encoder_misses[m][selected].sum() != int(row[f"{m}_2"]) for m in METHODS):
            raise ValueError(f"Scenario {scenario}, pass {row['pass_id']} disagrees with the original score")
    return summarize(scenario, passes, misses, encoder_misses)


def earlier_gps(data):
    verify_commitment(data, DEFAULT_OUTPUT, FREEZE_SHA)
    actions = {int(r["id"]): r for r in read_rows(DEFAULT_OUTPUT / "actions.csv")}
    score = json.loads((DEFAULT_OUTPUT / "score/results.json").read_text())
    saved = read_rows(DEFAULT_OUTPUT / "score/target_outcomes.csv")
    targets = []
    for r in saved:
        target = int(r["id"])
        if any(r[k] != v for k, v in actions[target].items()):
            raise ValueError(f"Scenario 34 target {target} differs from its committed action")
        targets.append({"id": target, "pass_id": int(r["pass_id"]), "power_path": r["power_path"]})
    retained, power, _ = scenario34_inputs.audit_and_load(
        data, targets, "test", freeze_path=DEFAULT_OUTPUT / "freeze.json", freeze_sha256=FREEZE_SHA)
    digest = hashlib.sha256(power.astype("<f8").tobytes()).hexdigest()
    if retained != targets or digest != score["scored_powers_sha256_float64_le"]:
        raise ValueError("Scenario 34 sweeps differ from the original blind score")
    misses = beam_misses(power)
    encoder_misses = {}
    for method, field in (("equal_frequency", "equal"), ("learned", "learned")):
        commands = [int(r[field]) for r in saved]
        flags = misses[np.arange(len(saved)), commands]
        if not np.array_equal(flags, [int(r[field + "_missed"]) for r in saved]):
            raise ValueError(f"Scenario 34 {field} differs from the target-level score")
        encoder_misses[method] = flags
    return summarize(34, [r["pass_id"] for r in targets], misses, encoder_misses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer-data", type=Path, default=replay.DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "all_pairs_review.csv")
    args = parser.parse_args()
    policies = json.loads((HERE / "results/policies.json").read_text())["scenarios"]
    passes = read_rows(HERE / "results/pass_misses.csv")
    rows = [same_epoch(args.position_data, int(s), policy, [r for r in passes if r["scenario"] == s])
            for s, policy in policies.items()]
    rows.append(earlier_gps(args.transfer_data))
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
