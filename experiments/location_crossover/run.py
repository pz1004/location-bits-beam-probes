"""Run from the workspace root with python -m experiments.location_crossover.run."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from baselines.location_bits import DEFAULT_DATA, best_shortlists, load_array, road_position
from baselines.road_segments import learn_segments
from .intervals import crossover, difference_bands


HERE = Path(__file__).resolve().parent
METHODS = ("equal_frequency", "learned")


def fit_equal_frequency(position, covered, bits, global_beam):
    cuts = np.unique(np.quantile(position, np.arange(1, 2**bits) / 2**bits))
    bins = np.searchsorted(cuts, position, side="right")
    beams = np.full(cuts.size + 1, global_beam, dtype=int)
    for region in np.unique(bins):
        beams[region] = covered[bins == region].sum(axis=0).argmax()
    return cuts, beams


def analyze(directory, scenario, protocol, gps_field="unit2_loc"):
    gps = load_array(directory, scenario, gps_field)
    power = load_array(directory, scenario, "unit1_pwr_60ghz")
    sequence = load_array(directory, scenario, "seq_index").astype(int)
    if (power.shape != (len(sequence), 64) or gps.shape != (len(sequence), 2)
            or not np.isfinite(power).all() or not np.isfinite(gps).all()
            or np.any(power <= 0) or np.any(np.diff(sequence) < 0)):
        raise ValueError(f"Unexpected measurements in scenario {scenario}")
    passes = np.unique(sequence)
    split = 3 * len(passes) // 4
    train = sequence < passes[split]
    position = road_position(gps, train)
    p_train = power[train]
    threshold = protocol["failure_threshold_db"]
    covered = p_train >= p_train.max(axis=1, keepdims=True) * 10**(-threshold / 10)
    single, pair = best_shortlists(covered)
    bits = protocol["bits"]
    models = {
        "equal_frequency": [fit_equal_frequency(position[train], covered, b, single[0]) for b in bits],
        "learned": [learn_segments(position[train], covered, b) for b in bits],
    }

    p_test = power[~train]
    peak = p_test.max(axis=1)
    powers = [p_test[:, pair].max(axis=1)]
    columns = ["radio"]
    for method in METHODS:
        for b, (cuts, beams) in zip(bits, models[method], strict=True):
            bins = np.searchsorted(cuts, position[~train], side="right")
            powers.append(p_test[np.arange(len(p_test)), beams[bins]])
            columns.append(f"{method}_{b}")
    misses = 10 * np.log10(peak[:, None] / np.column_stack(powers)) > threshold
    pass_ids, group, sizes = np.unique(sequence[~train], return_inverse=True, return_counts=True)
    counts = np.zeros((len(pass_ids), len(columns)), dtype=np.int64)
    np.add.at(counts, group, misses)
    est, low, high = difference_bands(sizes, counts, protocol, scenario)
    rates_pct = 100 * counts.sum(axis=0) / sizes.sum()
    margin = protocol["margin_pp"] / 100
    summary = {
        "scenario": scenario, "train_passes": split, "test_passes": len(pass_ids),
        "test_frames": len(p_test), "radio_failure_pct": rates_pct[0],
    }
    for index, method in enumerate(METHODS):
        for name, bands in (("observed", est), ("ci_low", low), ("ci_high", high)):
            summary[f"{method}_{name}_bits"] = crossover(bands[index], bits, margin)

    budget_rows = []
    for j, b in enumerate(bits):
        row = {"scenario": scenario, "bits": b, "radio_failure_pct": rates_pct[0]}
        for k, method in enumerate(METHODS):
            row[f"{method}_failure_pct"] = rates_pct[1 + k * len(bits) + j]
        for k, comparison in enumerate(("equal_minus_radio", "learned_minus_radio", "learned_minus_equal")):
            for label, values in (("diff_pp", est), ("ci_low_pp", low), ("ci_high_pp", high)):
                row[f"{comparison}_{label}"] = 100 * values[k, j]
        budget_rows.append(row)
    pass_rows = [
        {"scenario": scenario, "pass_id": pid, "frames": n, **dict(zip(columns, tally, strict=True))}
        for pid, n, tally in zip(pass_ids, sizes, counts, strict=True)
    ]
    policy = {
        "train_pass_ids": passes[:split].tolist(), "test_pass_ids": pass_ids.tolist(),
        "radio_pair_zero_based": [int(beam) for beam in pair],
    }
    for method in METHODS:
        policy[method] = [
            {"bits": b, "cuts": cuts.tolist(), "beams_zero_based": beams.tolist()}
            for b, (cuts, beams) in zip(bits, models[method], strict=True)
        ]
    return summary, budget_rows, pass_rows, policy


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    raw_protocol = (HERE / "protocol.json").read_bytes()
    protocol = json.loads(raw_protocol)
    summaries, budgets, passes = [], [], []
    policies = {"protocol_sha256": hashlib.sha256(raw_protocol).hexdigest(), "scenarios": {}}
    for scenario in protocol["scenarios"]:
        summary, budget_rows, pass_rows, policy = analyze(args.data, scenario, protocol)
        summaries.append(summary)
        budgets.extend(budget_rows)
        passes.extend(pass_rows)
        policies["scenarios"][str(scenario)] = policy
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "crossovers.csv", summaries)
    write_csv(args.output / "risk_by_budget.csv", budgets)
    write_csv(args.output / "pass_misses.csv", passes)
    (args.output / "policies.json").write_text(json.dumps(policies, indent=2) + "\n")
    print(f"Wrote {len(summaries)} scenarios and {len(passes)} held-out passes to {args.output}")


if __name__ == "__main__":
    main()
