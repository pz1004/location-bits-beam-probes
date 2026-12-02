"""Independent Scenario 34 checks using the committed commands, with optional native measurements."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..all_pairs_review import read_rows
from ..intervals import confidence_bands
from ..run import HERE
from ..scenario34_gap import FREEZE_SHA
from ..session_feasibility.inventory import metre_scale
from ..transfer_32_33 import clock_check
from ..transfer_32_33.replay import digest, store_json

RESULTS = Path(__file__).resolve().parent / "results"


def records(path):
    rows = read_rows(path)
    index = {int(r["id"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate target in " + str(path))
    return index


def verify(results, native=None):
    parent = HERE / "scenario34_results"
    spec = json.loads((results / "freeze.json").read_text())
    hashes = {results / "actions.csv": spec["action_sha256"], HERE / "gps_model.py": spec["training_code_sha256"],
              results.parent / "replay.py": spec["replay_sha256"], HERE / "full_gps_protocol.json": spec["neural_protocol_sha256"],
              parent / "freeze.json": FREEZE_SHA}
    if any(digest(p) != sha for p, sha in hashes.items()) or spec["original_freeze_sha256"] != FREEZE_SHA:
        raise ValueError("The staged commands, training source or original commitment have changed")
    actions = records(results / "actions.csv")
    original_actions = records(parent / "actions.csv")
    sweeps = records(results / "sweeps.csv")
    original = records(parent / "score/target_outcomes.csv")
    if original_actions.keys() != actions.keys() or sweeps.keys() != original.keys() or not sweeps.keys() <= actions.keys():
        raise ValueError("Eligible or scored target set differs")
    training = set(spec["fit_pass_ids"])
    validation = set(spec["validation_pass_ids"])
    held = set(spec["test_pass_ids"])
    prior = json.loads((parent / "freeze.json").read_text())
    if (training & validation or (training | validation) & held or training | validation != set(prior["fit_pass_ids"])
            or held != set(prior["test_pass_ids"]) or max(training) >= min(validation) or max(validation) >= min(held)):
        raise ValueError("Training, validation and test passes must be disjoint and ordered")
    columns = ("neural", "radio", "learned", "equal")
    tally = {}
    correct_peak = 0
    native_base = native / "34/scenario34" if native else None
    for idx, action in actions.items():
        parent_action = original_actions[idx]
        if any(action[k] != parent_action[k] for k in ("gps_id", "lag_us", "pass_id")) or int(action["lag_us"]) <= 0:
            raise ValueError(f"Earlier GPS does not match the original target {idx}")
        if idx not in sweeps:
            continue
        row, raw = sweeps[idx], original[idx]
        if any(action[k] != row[k] for k in action):
            raise ValueError("Staged command changed at score time")
        peak, power = float(row["peak_power"]), float(row["neural_power"])
        if peak != float(raw["oracle_power"]) or not 0 < power <= peak:
            raise ValueError("Invalid peak or selected power")
        if native:
            vector = np.loadtxt(native_base / raw["power_path"])
            if (vector.shape != (64,) or not np.isfinite(vector).all() or np.min(vector) < 0
                    or peak != np.max(vector) or vector[int(action["beam"])] != power):
                raise ValueError(f"Raw 64-slot measurement does not reproduce the reported choice at {idx}")
        correct_peak += int(power == peak)
        misses = [int(10 * np.log10(peak / v) > 3) for v in
                  (power, *(float(raw[k + "_power"]) for k in columns[1:]))]
        if misses != [int(row[k]) for k in columns]:
            raise ValueError("Log loss and threshold classification disagree")
        pid = int(row["pass_id"])
        tally.setdefault(pid, np.zeros(5, dtype=int))
        tally[pid] += [1, *misses]
    blocks = read_rows(results / "passes.csv")
    if ([int(r["pass_id"]) for r in blocks] != sorted(held) or set(tally) != held
            or any([int(r[k]) for k in ("n", *columns)] != tally[int(r["pass_id"])].tolist() for r in blocks)):
        raise ValueError("Pass totals differ from independently counted decisions")
    counts = np.stack([tally[p] for p in sorted(held)])
    protocol = json.loads((HERE / "protocol.json").read_text())
    bands = 100 * np.array(confidence_bands(counts[:, 0], counts[:, 1:2] - counts[:, 2:], protocol, 34))
    comparisons = read_rows(results / "comparison.csv")
    if [r["comparator"] for r in comparisons] != list(columns[1:]):
        raise ValueError("The simultaneous family must contain the three specified comparators")
    for j, row in enumerate(comparisons):
        if (int(row["neural"]) != counts[:, 1].sum()
                or int(row["comparator_misses"]) != counts[:, j + 2].sum()
                or int(row["n"]) != len(sweeps) or int(row["passes"]) != len(held)
                or not np.array_equal(bands[:, j], [float(row[k]) for k in (
                    "neural_minus_comparator_pp", "simultaneous_low_pp", "simultaneous_high_pp")])):
            raise ValueError("Archived neural comparison differs")
    audit = {"eligible": len(actions), "scored": len(sweeps), "scored_distinct_beams": len({r["beam"] for r in sweeps.values()}),
             "scored_exact_peak": correct_peak, "native_slot_index_base": 0,
             "distinct_passes_fit_validation_test": [len(training), len(validation), len(held)],
             "training_and_scoring_rf_id_overlap": 0,
             "interval_family": "Three full-coordinate-minus-comparator contrasts, common maximum absolute centered "
             "deviation, 100000 shared whole-pass draws, seed 20261155, nominal within-recording 95%."}
    if native:
        windows, _ = clock_check.eligible_windows(native, 34)
        # Check both fit availability and physical overlap using only location and eligibility at this step.
        development = [r for r in windows if r["pass_id"] in training | validation]
        test = [r for r in windows if r["id"] in sweeps]
        if {r["id"] for r in test} & {r["id"] for r in development} or {r["gps_id"] for r in test} & {
                r["gps_id"] for r in development}:
            raise ValueError("Training/test share a native target or GPS source ID")
        # Include only structurally valid RF targets in the nearest-training-fix diagnostic.
        from ..scenario34_inputs import audit_and_load
        complete, _, _ = audit_and_load(native, development, "fit")
        fit_coords = np.asarray([r["gps"] for r in complete if r["pass_id"] in training])
        coords = np.asarray([r["gps"] for r in test])
        scale = metre_scale(fit_coords[:, 0].mean())
        distances = np.stack([np.min(np.linalg.norm((fit_coords - xy) * scale, axis=1)) for xy in coords])
        audit.update({
            "scored_targets_sharing_optimization_gps_coordinates_exactly": int(np.count_nonzero(distances == 0)),
            "scored_targets_to_nearest_optimization_gps_median_m": float(np.median(distances)),
            "scored_targets_to_nearest_optimization_gps_p90_m": float(np.percentile(distances, 90)),
            "scored_targets_to_nearest_optimization_gps_max_m": float(np.max(distances)),
            "scored_targets_within_1m_of_optimization_fix": int(np.count_nonzero(distances <= 1)),
            "development_and_scored_gps_source_id_overlap": 0,
        })
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-data", type=Path)
    parser.add_argument("--save", type=Path, help="Write the raw cross-check to a new JSON file")
    args = parser.parse_args()
    result = verify(RESULTS, args.native_data)
    if args.save:
        if not args.native_data:
            raise ValueError("Use native data for the full audit")
        store_json(args.save, result)
    else:
        saved = json.loads((RESULTS.parent / "independent_check.json").read_text())
        if any(saved[k] != v for k, v in result.items()):
            raise ValueError("Independent verification differs from archived outcomes")
        print("Scenario 34 neural decisions, measured power losses and paired intervals agree.")
