"""Run with python -m experiments.location_crossover.calibrated_segments."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from baselines.location_bits import DEFAULT_DATA
from .intervals import confidence_bands, crossover
from .run import HERE, METHODS, analyze, write_csv


def frozen_bytes(path, expected):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"File differs from the recorded analysis input: {path}")
    return contents


def road_contrasts(rows, bits):
    radio = np.array([int(row["radio"]) for row in rows])[:, None]
    equal, learned = [np.array([[int(row[f"{method}_{b}"]) for b in bits] for row in rows])
                      for method in METHODS]
    return np.column_stack((equal - radio, learned - radio, learned - equal))


def pass_signature(rows, radio_key):
    return [(int(r["pass_id"]), int(r["frames"]), int(r[radio_key])) for r in rows]


def expanded_crossovers(scenario, calibrated, raw, neural, parent):
    bits = parent["bits"]
    signature = pass_signature(calibrated, "radio")
    if signature != pass_signature(raw, "radio"):
        raise ValueError(f"Original road and calibrated pass records diverged in scenario {scenario}")
    neural_deltas = []
    for field in ("unit2_loc", "unit2_loc_cal"):
        rows = [r for r in neural if r["gps_field"] == field]
        if pass_signature(rows, "radio_misses") != signature:
            raise ValueError(f"Neural comparison differs in scenario {scenario}, input {field}")
        neural_deltas.append([int(r["gps_misses"]) - int(r["radio_misses"]) for r in rows])
    family = np.column_stack((road_contrasts(calibrated, bits), road_contrasts(raw, bits),
                              *neural_deltas))
    sizes = [row["frames"] for row in calibrated]
    bands = confidence_bands(sizes, family, parent, scenario)
    summary = {"scenario": scenario, "contrasts": family.shape[1]}
    for i, method in enumerate(METHODS):
        block = slice(i * len(bits), (i + 1) * len(bits))
        for name, band in zip(("observed", "ci_low", "ci_high"), bands, strict=True):
            summary[f"{method}_{name}_bits"] = crossover(band[block], bits, parent["margin_pp"] / 100)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "calibrated_segments_results")
    args = parser.parse_args()
    plan = (HERE / "calibrated_segments_protocol.json").read_bytes()
    spec = json.loads(plan)
    parent = json.loads(frozen_bytes(HERE / "protocol.json", spec["parent_sha256"]))
    saved = json.loads(frozen_bytes(HERE / "results/policies.json", spec["policies_sha256"]))
    raw = list(csv.DictReader(frozen_bytes(HERE / "results/pass_misses.csv",
                                          spec["raw_pass_misses_sha256"]).decode().splitlines()))
    neural = list(csv.DictReader(frozen_bytes(HERE / "full_gps_results/pass_misses.csv",
                                             spec["neural_pass_misses_sha256"]).decode().splitlines()))
    policies = {"protocol_sha256": hashlib.sha256(plan).hexdigest(), "gps_field": spec["gps_field"],
                "scenarios": {}}
    summaries, sensitivities, budgets, passes = [], [], [], []
    for scenario in spec["scenarios"]:
        summary, risks, pass_rows, policy = analyze(args.data, scenario, parent, spec["gps_field"])
        original = saved["scenarios"][str(scenario)]
        for key in ("train_pass_ids", "test_pass_ids", "radio_pair_zero_based"):
            if original[key] != policy[key]:
                raise ValueError(f"Frozen {key} differs in scenario {scenario}")
        sensitivity = expanded_crossovers(
            scenario, pass_rows, [r for r in raw if int(r["scenario"]) == scenario],
            [r for r in neural if int(r["scenario"]) == scenario], parent)
        summaries.append(summary)
        sensitivities.append(sensitivity)
        budgets.extend(risks)
        passes.extend(pass_rows)
        policies["scenarios"][str(scenario)] = policy

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "crossovers.csv", summaries)
    write_csv(args.output / "expanded_family.csv", sensitivities)
    write_csv(args.output / "risk_by_budget.csv", budgets)
    write_csv(args.output / "pass_misses.csv", passes)
    (args.output / "policies.json").write_text(json.dumps(policies, indent=2) + "\n")


if __name__ == "__main__":
    main()
