"""Replay frozen road maps with raw, training-translated and released calibrated GPS."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from baselines.location_bits import DEFAULT_DATA, load_array, road_position
from ..all_pairs_review import beam_misses, read_rows
from ..calibrated_segments import frozen_bytes
from ..intervals import confidence_bands
from ..run import HERE, METHODS, write_csv

FOLDER = Path(__file__).resolve().parent
ARMS = ("raw", "translated", "released", "raw_refit")
COMPARISONS = (("translated", "raw"), ("released", "raw"), ("released", "translated"))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pass_projection(training_gps, target_gps):
    """Use the original training-only projection and preserve the coordinate units of its cuts."""
    positions = np.concatenate((training_gps, target_gps))
    fit = np.arange(len(positions)) < len(training_gps)
    return road_position(positions, fit)[~fit]


def translation(raw, calibrated, train_passes):
    """Take the componentwise median of the within-pass mean offsets, with each pass weighted once."""
    scale = (6_371_000 * np.pi / 180) * np.array([1, np.cos(np.deg2rad(raw[:, 0].mean()))])
    offsets = (calibrated - raw) * scale
    by_pass = {int(p): offsets[train_passes == p].mean(axis=0) for p in np.unique(train_passes)}
    median = np.median(list(by_pass.values()), axis=0)
    record = {
        "training_pass_mean_offsets_north_east_m": {k: v.tolist() for k, v in by_pass.items()},
        "sweep_weighted_median_offset_magnitude_m": float(np.median(np.linalg.norm(offsets, axis=1))),
        "training_median_translation_north_east_m": median.tolist(),
        "translation_lat_lon_deg": (median / scale).tolist(),
    }
    return median / scale, record


def make_actions(directory, scenario, cal_map, raw_map):
    for key in ("train_pass_ids", "test_pass_ids", "radio_pair_zero_based"):
        if cal_map[key] != raw_map[key]:
            raise ValueError(f"Raw and calibrated policies disagree on {key} in Scenario {scenario}")
    passes = load_array(directory, scenario, "seq_index").astype(int)
    raw = load_array(directory, scenario, "unit2_loc")
    calibrated = load_array(directory, scenario, "unit2_loc_cal")
    train = np.isin(passes, cal_map["train_pass_ids"])
    test = np.isin(passes, cal_map["test_pass_ids"])
    if (not np.array_equal(test, ~train) or np.any(np.diff(passes) < 0)
            or raw.shape != (len(passes), 2) or calibrated.shape != raw.shape
            or not np.isfinite(raw).all() or not np.isfinite(calibrated).all()):
        raise ValueError(f"Inconsistent position data in Scenario {scenario}")
    shift, record = translation(raw[train], calibrated[train], passes[train])
    # All three input-control arms use the calibrated map. The fourth reproduces the raw-map reference.
    test_inputs = (raw[test], raw[test] + shift, calibrated[test])
    projected = [pass_projection(calibrated[train], x) for x in test_inputs]
    projected.append(pass_projection(raw[train], raw[test]))
    rows = []
    ids = np.flatnonzero(test)
    for method in METHODS:
        for cm, rm in zip(cal_map[method], raw_map[method], strict=True):
            if cm["bits"] != rm["bits"]:
                raise ValueError("Map payload mismatch")
            indices = []
            for x, model in zip(projected, (cm, cm, cm, rm), strict=True):
                code = np.searchsorted(model["cuts"], x, side="right")
                indices.append(np.asarray(model["beams_zero_based"])[code])
            for j, sweep in enumerate(ids):
                row = {"scenario": scenario, "id": int(sweep), "pass_id": int(passes[sweep]),
                       "encoder": method, "bits": cm["bits"]}
                row.update({f"{arm}_beam": int(index[j]) for arm, index in zip(ARMS, indices, strict=True)})
                rows.append(row)
    return rows, record


def summarize(rows):
    counts = {"sweeps": len(rows)}
    for name in (*ARMS, "fixed_radio"):
        counts[f"{name}_misses"] = sum(r[f"{name}_missed"] for r in rows)
    for new, old in COMPARISONS:
        tag = f"{new}_vs_{old}"
        counts[f"{tag}_switches"] = sum(r[f"{new}_beam"] != r[f"{old}_beam"] for r in rows)
        counts[f"{tag}_repairs"] = sum(r[f"{old}_missed"] and not r[f"{new}_missed"] for r in rows)
        counts[f"{tag}_new_misses"] = sum(r[f"{new}_missed"] and not r[f"{old}_missed"] for r in rows)
        if counts[f"{new}_misses"] - counts[f"{old}_misses"] != counts[f"{tag}_new_misses"] - counts[f"{tag}_repairs"]:
            raise ValueError(f"Unreconciled outcomes for {tag}")
    return counts


def scenario_scores(directory, scenario, actions, cal_map, radio, archives, protocol):
    rows = [r for r in actions if r["scenario"] == scenario]
    misses = beam_misses(load_array(directory, scenario, "unit1_pwr_60ghz"))
    ids = [int(r["id"]) for r in radio]
    by_id = dict(zip(ids, radio, strict=True))
    if len(by_id) != len(radio):
        raise ValueError("Repeated radio sweep ID")
    for row in rows:
        i = row["id"]
        archived = by_id[i]
        if row["pass_id"] != int(archived["pass_id"]):
            raise ValueError("Sweep/pass join differs from the original archive")
        row["fixed_radio_missed"] = int(misses[i, cal_map["radio_pair_zero_based"]].all())
        for arm in ARMS:
            row[f"{arm}_missed"] = int(misses[i, row[f"{arm}_beam"]])
        if row["fixed_radio_missed"] != int(archived["radio_missed"]):
            raise ValueError("Original fixed-radio outcome differs by sweep")
        method = row["encoder"]
        if row["bits"] == 2 and (row["raw_refit_beam"] != int(archived[f"{method}_beam"]) or
                                 row["raw_refit_missed"] != int(archived[f"{method}_missed"])):
            raise ValueError("Original two-bit raw outcome differs by sweep")

    pass_results, totals, contrast_names, differences = [], [], [], []
    for method in METHODS:
        for bits in protocol["bits"]:
            selected = [r for r in rows if r["encoder"] == method and r["bits"] == bits]
            if [r["id"] for r in selected] != ids:
                raise ValueError("Scored sweep list differs from the original radio schedule")
            key = {"scenario": scenario, "encoder": method, "bits": bits}
            totals.append({**key, **summarize(selected)})
            groups = []
            for pid in cal_map["test_pass_ids"]:
                group = summarize([r for r in selected if r["pass_id"] == pid])
                for arm, archive in archives.items():
                    original = archive[scenario, pid]
                    if (group["sweeps"] != int(original["frames"]) or
                            group["fixed_radio_misses"] != int(original["radio"]) or
                            group[f"{arm}_misses"] != int(original[f"{method}_{bits}"])):
                        raise ValueError(f"Frozen {arm} outcomes differ at {scenario}, {pid}, {method}, {bits}")
                groups.append(group)
                pass_results.append({**key, "pass_id": pid, **group})
            for new, old in COMPARISONS:
                contrast_names.append({**key, "new_arm": new, "reference_arm": old})
                differences.append([r[f"{new}_misses"] - r[f"{old}_misses"] for r in groups])
    sizes = [int(archives["released"][scenario, pid]["frames"]) for pid in cal_map["test_pass_ids"]]
    estimates, lows, highs = confidence_bands(sizes, np.asarray(differences).T, protocol, scenario)
    contrasts = []
    for key, est, low, high in zip(contrast_names, estimates, lows, highs, strict=True):
        if key["bits"] == 0:
            low = high = 0.0
        contrasts.append({**key, "test_passes": len(sizes), "sweeps": sum(sizes), "difference_pp": 100 * est,
                          "simultaneous_low_pp": 100 * low, "simultaneous_high_pp": 100 * high})
    return rows, pass_results, totals, contrasts


def archived_passes(path, digest):
    text = frozen_bytes(path, digest).decode().splitlines()
    return {(int(r["scenario"]), int(r["pass_id"])): r for r in csv.DictReader(text)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {args.output}")
    spec = json.loads((FOLDER / "protocol.json").read_text())
    cal_dir, raw_dir = HERE / "calibrated_segments_results", HERE / "results"
    raw_maps = json.loads(frozen_bytes(raw_dir / "policies.json", spec["raw_policy_sha256"]))
    cal_maps = json.loads(frozen_bytes(cal_dir / "policies.json", spec["calibrated_policy_sha256"]))
    parent = json.loads(frozen_bytes(HERE / "protocol.json", raw_maps["protocol_sha256"]))
    if cal_maps["protocol_sha256"] != checksum(HERE / "calibrated_segments_protocol.json"):
        raise ValueError("Calibrated parent protocol changed")
    maps = cal_maps["scenarios"]
    actions, offsets = [], {}
    for scenario in spec["scenarios"]:
        rows, fitted = make_actions(args.data, scenario, maps[str(scenario)], raw_maps["scenarios"][str(scenario)])
        actions.extend(rows)
        offsets[scenario] = fitted
    action_path = args.output / "actions.csv"
    write_csv(action_path, actions)
    freeze = {"protocol_sha256": checksum(FOLDER / "protocol.json"), "actions_sha256": checksum(action_path),
              "calibrated_maps_sha256": spec["calibrated_policy_sha256"], "raw_maps_sha256": spec["raw_policy_sha256"],
              "translations": offsets}
    freeze_path = args.output / "freeze.json"
    freeze_path.write_text(json.dumps(freeze, indent=2) + "\n")

    # Only now read the RF data and the archived test outcomes.
    radio_path = HERE / "radio_selection/results/score/sweeps.csv"
    radio = list(csv.DictReader(frozen_bytes(radio_path, spec["radio_sweeps_sha256"]).decode().splitlines()))
    archives = {"raw_refit": archived_passes(raw_dir / "pass_misses.csv", spec["raw_passes_sha256"]),
                "released": archived_passes(cal_dir / "pass_misses.csv", spec["calibrated_passes_sha256"])}
    if checksum(action_path) != json.loads(freeze_path.read_text())["actions_sha256"]:
        raise ValueError("Actions changed after freeze")
    actions = [{k: v if k == "encoder" else int(v) for k, v in row.items()} for row in read_rows(action_path)]
    combined = [[], [], [], []]
    for scenario in spec["scenarios"]:
        scored = scenario_scores(args.data, scenario, actions, maps[str(scenario)],
                                 [r for r in radio if int(r["scenario"]) == scenario], archives, parent)
        for output_rows, rows in zip(combined, scored, strict=True):
            output_rows.extend(rows)
    for filename, rows in zip(("outcomes.csv", "passes.csv", "summary.csv", "contrasts.csv"), combined, strict=True):
        write_csv(args.output / filename, rows)
    print(f"Reconciled {len(actions)} sweep-encoder-budget rows. Freeze SHA-256 {checksum(freeze_path)}")


if __name__ == "__main__":
    main()
