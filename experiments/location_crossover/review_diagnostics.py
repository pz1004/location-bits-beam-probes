"""Audit existing calibrated-road results. Run with python -m experiments.location_crossover.review_diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from baselines.location_bits import DEFAULT_DATA, load_array, road_position
from .run import HERE, METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__.split(".")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Gathered_data_DEV directory")
    data = parser.parse_args().data
    folder = HERE / "calibrated_segments_results"
    policies = json.loads((folder / "policies.json").read_text())["scenarios"]
    with (folder / "pass_misses.csv").open() as stream:
        saved = list(csv.DictReader(stream))

    for name, policy in policies.items():
        scenario = int(name)
        ids = load_array(data, scenario, "seq_index")
        raw = load_array(data, scenario, "unit2_loc")
        corrected = load_array(data, scenario, "unit2_loc_cal")
        train = np.isin(ids, policy["train_pass_ids"])
        test = np.isin(ids, policy["test_pass_ids"])

        # Local north/east displacement, evaluated on the training passes only.
        meters_per_degree = (np.pi / 180) * 6_371_000
        scale = meters_per_degree * np.array([1, np.cos(np.deg2rad(raw[train, 0].mean()))])
        offsets = (corrected[train] - raw[train]) * scale
        groups = [offsets[ids[train] == run] for run in policy["train_pass_ids"]]
        by_pass = np.array([group.mean(axis=0) for group in groups])
        print(f"Scenario {scenario} training GPS displacement in metres")
        print(f"  Frame-weighted median magnitude: {np.median(np.linalg.norm(offsets, axis=1)):.2f}")
        print(f"  Largest within-pass component range: {max(np.ptp(g, axis=0).max() for g in groups):.3g}")
        print(f"  Distinct mean offsets at 1 mm resolution: {len(np.unique(by_pass.round(3), axis=0))}"
              f" across {len(groups)} passes")

        # The complete sweep is used only after beam selection, to explain failures.
        x = road_position(corrected, train)[test]
        p = load_array(data, scenario, "unit1_pwr_60ghz")[test]
        unusable = 10 * np.log10(p.max(axis=1, keepdims=True) / p) > 3
        recorded = [row for row in saved if int(row["scenario"]) == scenario]
        print(f"  Held-out frames: {len(p)}")
        print("  Method, bits, distinct beams, no qualifying beam in menu, wrong selection, total failures")
        for method in METHODS:
            for model in policy[method]:
                bits = model["bits"]
                menu = np.array(model["beams_zero_based"])
                encoded = np.searchsorted(model["cuts"], x, side="right")
                failed = unusable[np.arange(len(p)), menu[encoded]]
                unavailable = unusable[:, menu].all(axis=1)
                wrong = failed & ~unavailable
                expected = sum(int(row[f"{method}_{bits}"]) for row in recorded)
                if int(unavailable.sum() + wrong.sum()) != expected:
                    raise ValueError("Replayed counts differ from the frozen result")
                print(f"  {method}, {bits}, {len(np.unique(menu))}, "
                      f"{unavailable.sum()}, {wrong.sum()}, {expected}")


if __name__ == "__main__":
    main()
