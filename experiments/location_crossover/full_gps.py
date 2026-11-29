"""Run locally with python -m experiments.location_crossover.full_gps.

Tested with Python 3.11, NumPy 1.26.4 and CPU PyTorch 2.0.1. --repo accepts
the Morais et al. checkout containing train_test_func.py and Gathered_data_DEV.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from baselines.location_bits import DEFAULT_DATA, load_array
from .gps_model import fit_predict
from .intervals import confidence_bands
from .run import HERE, write_csv


def checked_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"File differs from the frozen input: {path}")
    return data


def analyze(repo, scenario, extension, parent, policy, counts):
    directory = repo / "Gathered_data_DEV"
    sequence = load_array(directory, scenario, "seq_index")
    power = load_array(directory, scenario, "unit1_pwr_60ghz")
    dev_ids = policy["train_pass_ids"]
    test_ids = np.array(policy["test_pass_ids"])
    split = 3 * len(dev_ids) // 4
    fit, val, test = [np.flatnonzero(np.isin(sequence, ids))
                      for ids in (dev_ids[:split], dev_ids[split:], test_ids)]
    fit_targets = power[fit].argmax(axis=1)
    val_targets = power[val].argmax(axis=1)
    fields = ["unit2_loc"]
    if scenario in extension["author_calibrated_in_this_study"]:
        fields.append("unit2_loc_cal")

    metadata = {"fit_pass_ids": dev_ids[:split], "validation_pass_ids": dev_ids[split:],
                "test_pass_ids": test_ids.tolist(), "models": {}}
    predictions = {}
    for field in fields:
        gps = load_array(directory, scenario, field)
        predictions[field], metadata["models"][field] = fit_predict(
            repo / "train_test_func.py", gps, fit, val, test,
            fit_targets, val_targets, extension["seed"])

    test_power = power[test]
    peak = test_power.max(axis=1)
    radio_power = test_power[:, policy["radio_pair_zero_based"]].max(axis=1)
    selected = np.column_stack([test_power[np.arange(len(test)), beams]
                                for beams in predictions.values()])
    threshold = parent["failure_threshold_db"]
    radio_miss = 10 * np.log10(peak / radio_power) > threshold
    miss = 10 * np.log10(peak[:, None] / selected) > threshold
    ids, group, sizes = np.unique(sequence[test].astype(int), return_inverse=True, return_counts=True)
    reported_sizes = np.array([int(row["frames"]) for row in counts])
    radio = np.array([int(row["radio"]) for row in counts])
    if (not np.array_equal(ids, test_ids) or not np.array_equal(ids, [int(r["pass_id"]) for r in counts])
            or not np.array_equal(sizes, reported_sizes)
            or not np.array_equal(np.bincount(group[radio_miss], minlength=len(ids)), radio)):
        raise ValueError(f"Original pass split or radio comparison differs in scenario {scenario}")
    gps_counts = np.zeros((len(ids), len(fields)), dtype=np.int64)
    np.add.at(gps_counts, group, miss)
    equal, learned = [np.array([[int(row[f"{name}_{b}"]) for b in parent["bits"]] for row in counts])
                      for name in ("equal_frequency", "learned")]
    deltas = np.column_stack((equal - radio[:, None], learned - radio[:, None],
                              learned - equal, gps_counts - radio[:, None]))
    estimate, lower, upper = confidence_bands(sizes, deltas, parent, scenario)

    summaries, pass_rows, frame_rows = [], [], []
    for col, field in enumerate(fields):
        contrast = deltas.shape[1] - len(fields) + col
        summaries.append({
            "scenario": scenario, "gps_field": field, "author_input": field == fields[-1],
            "test_passes": len(ids), "test_frames": len(test), "gps_misses": gps_counts[:, col].sum(),
            "radio_misses": radio.sum(), "gps_failure_pct": 100 * miss[:, col].mean(),
            "radio_failure_pct": 100 * radio_miss.mean(), "gps_minus_radio_pp": 100 * estimate[contrast],
            "ci_low_pp": 100 * lower[contrast], "ci_high_pp": 100 * upper[contrast],
            "demonstrated_match": 100 * upper[contrast] <= parent["margin_pp"]})
        pass_rows.extend({"scenario": scenario, "gps_field": field, "pass_id": pid, "frames": size,
                          "gps_misses": n, "radio_misses": r}
                         for pid, size, n, r in zip(ids, sizes, gps_counts[:, col], radio, strict=True))
        frame_rows.extend({
            "scenario": scenario, "gps_field": field, "frame_zero_based": frame, "pass_id": ids[group[i]],
            "beam_zero_based": predictions[field][i], "best_of_64": peak[i],
            "gps_beam_power": selected[i, col], "best_radio_pair_power": radio_power[i],
        } for i, frame in enumerate(test))
    return summaries, pass_rows, frame_rows, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=DEFAULT_DATA.parent)
    parser.add_argument("--output", type=Path, default=HERE / "full_gps_results")
    args = parser.parse_args()
    raw = (HERE / "full_gps_protocol.json").read_bytes()
    extension = json.loads(raw)
    parent = json.loads(checked_bytes(HERE / "protocol.json", extension["parent_sha256"]))
    policies = json.loads(checked_bytes(HERE / "results/policies.json", extension["policies_sha256"]))
    counts = checked_bytes(HERE / "results/pass_misses.csv", extension["original_misses_sha256"])
    original = list(csv.DictReader(counts.decode().splitlines()))
    metadata = {"extension_sha256": hashlib.sha256(raw).hexdigest(),
                "numpy": np.__version__, "torch": torch.__version__, "scenarios": {}}
    summaries, pass_rows, frame_rows = [], [], []
    for s in extension["scenarios"]:
        result, passes, frames, fits = analyze(
            args.repo, s, extension, parent, policies["scenarios"][str(s)],
            [row for row in original if int(row["scenario"]) == s])
        summaries.extend(result)
        pass_rows.extend(passes)
        frame_rows.extend(frames)
        metadata["scenarios"][str(s)] = fits
        print(f"Finished scenario {s}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "comparison.csv", summaries)
    write_csv(args.output / "pass_misses.csv", pass_rows)
    write_csv(args.output / "decisions.csv", frame_rows)
    (args.output / "fits.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
