"""Fit on 32, commit GPS-only actions, and score those actions once on 33."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from baselines.location_bits import best_shortlists
from baselines.road_segments import learn_segments
from ..intervals import confidence_bands
from ..run import fit_equal_frequency, write_csv
from .clock_check import eligible_windows

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path.home() / ".cache/ai-beamforming/deepsense-transfer"
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
METHODS = ("radio", "equal", "learned")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store_json(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def usable_power(power):
    if power.shape != (64,):
        raise ValueError(f"Expected a 64-beam sweep, got {power.shape}")
    return np.isfinite(power).all() and power.min() >= 0 and power.max() > 0


def scoreable_windows(data, scenario, windows):
    base = data / str(scenario) / f"scenario{scenario}"
    rows, powers = [], []
    for row in windows:
        power = np.loadtxt(base / row["power_path"])
        if usable_power(power):
            rows.append(row)
            powers.append(power)
    return rows, np.stack(powers)


def road_coordinates(rows, projection):
    gps = np.array([row["gps"] for row in rows])
    return ((gps - projection["center_lat_lon"]) * [1, projection["east_scale"]]) @ projection["axis"]


def fit(rows, powers):
    gps = np.array([row["gps"] for row in rows])
    center = gps.mean(axis=0)
    scale = float(np.cos(np.deg2rad(center[0])))
    _, _, axes = np.linalg.svd((gps - center) * [1, scale], full_matrices=False)
    axis = axes[0] * np.sign(axes[0, np.argmax(np.abs(axes[0]))])
    projection = {"center_lat_lon": center.tolist(), "east_scale": scale, "axis": axis.tolist()}
    pos = road_coordinates(rows, projection)
    hits = powers >= powers.max(axis=1, keepdims=True) * 10 ** (-PROTOCOL["failure_threshold_db"] / 10)
    single, pair = best_shortlists(hits)
    models = {"projection": projection, "radio_pair": [int(b) for b in pair]}
    equal = fit_equal_frequency(pos, hits, PROTOCOL["bits"], single[0])
    learned = learn_segments(pos, hits, PROTOCOL["bits"])
    for name, (cuts, beams) in zip(("equal", "learned"), (equal, learned), strict=True):
        models[name] = {"cuts": cuts.tolist(), "beams": beams.tolist()}
    return models


def actions(rows, models):
    pos = road_coordinates(rows, models["projection"])
    selected = {}
    for method in ("equal", "learned"):
        model = models[method]
        bins = np.searchsorted(model["cuts"], pos, side="right")
        selected[method] = np.asarray(model["beams"])[bins]
    for i, row in enumerate(rows):
        yield {"id": row["id"], "pass_id": row["pass_id"], "gps_id": row["gps_id"],
               "lag_us": row["lag_us"], "radio_1": models["radio_pair"][0],
               "radio_2": models["radio_pair"][1], "equal": int(selected["equal"][i]),
               "learned": int(selected["learned"][i])}


def locked_files(data):
    root = HERE.parents[2]
    files = [HERE / f for f in ("protocol.json", "clock_check.py", "index_check.py", "replay.py")]
    files += [HERE.parent / f for f in ("run.py", "intervals.py", "protocol.json")]
    files += [root / "baselines" / f for f in ("road_segments.py", "location_bits.py")]
    hashes = {str(f.relative_to(root)): digest(f) for f in files}
    for s in (32, 33):
        path = Path(str(s)) / f"scenario{s}/scenario{s}_dev.csv"
        hashes[str(path)] = digest(data / path)
    challenge = "ml_challenge_dev_radar_pos.csv"
    hashes[challenge] = digest(data / challenge)
    if hashes[challenge] != PROTOCOL["challenge_sha256"]:
        raise ValueError("Challenge table does not match the registered release")
    if digest(HERE.parent / "protocol.json") != PROTOCOL["parent_protocol_sha256"]:
        raise ValueError("Parent crossover protocol changed")
    return hashes


def freeze(data, output, index_check):
    if (output / "freeze.json").exists() or (output / "actions.csv").exists():
        raise FileExistsError("Choose a new output directory for a new freeze")
    audit = json.loads(index_check.read_text())
    if not audit.get("passed"):
        raise ValueError("Blinded index check has not passed")
    hashes = locked_files(data)
    if audit["protocol_sha256"] != digest(HERE / "protocol.json"):
        raise ValueError("Index check used a different protocol")
    for scenario in (32, 33):
        key = f"{scenario}/scenario{scenario}/scenario{scenario}_dev.csv"
        if hashes[key] != audit["scenarios"][str(scenario)]["manifest_sha256"]:
            raise ValueError("Index check used a different manifest")
    train, _ = eligible_windows(data, 32)
    rows, powers = scoreable_windows(data, 32, train)
    models = fit(rows, powers)
    target, _ = eligible_windows(data, 33)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "actions.csv", list(actions(target, models)))
    frozen = {
        "freeze_utc": datetime.now(timezone.utc).isoformat(),
        "code_and_input_sha256": hashes, "index_check_sha256": digest(index_check),
        "action_sha256": digest(output / "actions.csv"), "beam_index_base": 0,
        "training_sweeps_sha256_float64_le": hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest(),
        "train_gps_eligible": len(train), "train_scored_for_fit": len(rows),
        "train_pass_ids": sorted({r["pass_id"] for r in rows}), "models": models,
    }
    store_json(output / "freeze.json", frozen)
    print("Frozen policy and actions:", digest(output / "freeze.json"))


def score(data, output, expected, index_check):
    path = output / "freeze.json"
    if not expected or digest(path) != expected:
        raise ValueError("Provide the pre-scoring SHA-256 of freeze.json")
    frozen = json.loads(path.read_text())
    if (frozen["code_and_input_sha256"] != locked_files(data)
            or frozen["index_check_sha256"] != digest(index_check)
            or frozen["action_sha256"] != digest(output / "actions.csv")):
        raise ValueError("Frozen inputs or actions changed")
    if (output / "results.json").exists():
        raise FileExistsError("A result already exists for this run")
    target, _ = eligible_windows(data, 33)
    with (output / "actions.csv").open() as f:
        plan = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if plan != list(actions(target, frozen["models"])):
        raise ValueError("Pre-scoring actions differ from the frozen policies")
    rows, powers = scoreable_windows(data, 33, target)
    by_id = {a["id"]: a for a in plan}
    chosen = [by_id[r["id"]] for r in rows]
    ix = np.arange(len(rows))
    cols = {k: [a[k] for a in chosen] for k in ("radio_1", "radio_2", "equal", "learned")}
    probed = np.column_stack((np.maximum(powers[ix, cols["radio_1"]], powers[ix, cols["radio_2"]]),
                              powers[ix, cols["equal"]], powers[ix, cols["learned"]]))
    misses = probed < powers.max(axis=1, keepdims=True) * 10 ** (-PROTOCOL["failure_threshold_db"] / 10)
    ids, groups, sizes = np.unique([r["pass_id"] for r in rows], return_inverse=True, return_counts=True)
    counts = np.zeros((len(ids), 3), dtype=np.int64)
    np.add.at(counts, groups, misses)
    deltas = counts[:, [2]] - counts[:, :2]
    bands = 100 * np.array(confidence_bands(sizes, deltas, PROTOCOL, scenario=33)).T
    comparisons = {
        name: dict(zip(("diff_pp", "ci_low_pp", "ci_high_pp"), band, strict=True))
        for name, band in zip(("learned_minus_radio", "learned_minus_equal"), bands, strict=True)
    }
    pass_rows = [{"pass_id": int(pid), "frames": int(n), **dict(zip(METHODS, row.tolist(), strict=True))}
                 for pid, n, row in zip(ids, sizes, counts, strict=True)]
    write_csv(output / "pass_misses.csv", pass_rows)
    result = {
        "score_utc": datetime.now(timezone.utc).isoformat(), "freeze_sha256": expected,
        "gps_eligible": len(target), "scored": len(rows), "passes": len(ids),
        "test_sweeps_sha256_float64_le": hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest(),
        "scored_epoch_lead_us_min_median_max": [float(x) for x in np.percentile(
            [r["lag_us"] for r in rows], [0, 50, 100])],
        "misses": dict(zip(METHODS, counts.sum(axis=0).tolist(), strict=True)),
        "failure_pct": dict(zip(METHODS, 100 * counts.sum(axis=0) / sizes.sum(), strict=True)),
        "simultaneous_95_percent": comparisons, "matches_radio": bool(bands[0, 2] <= 0),
        "beats_equal": bool(bands[1, 2] < 0),
    }
    store_json(output / "results.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "score"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--index-check", type=Path, default=HERE / "index_check.json")
    parser.add_argument("--freeze-sha256")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.data, args.output, args.index_check)
    else:
        score(args.data, args.output, args.freeze_sha256, args.index_check)
