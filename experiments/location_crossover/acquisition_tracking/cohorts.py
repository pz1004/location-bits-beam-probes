"""Load one side of the original chronological split, preserving the original decisions."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from baselines.location_bits import load_array, road_position
from .. import scenario34_inputs
from ..all_pairs_review import read_rows
from ..run import HERE, METHODS
from ..scenario34_freeze import DEFAULT_OUTPUT, verify_commitment
from ..scenario34_gap import FREEZE_SHA
from ..transfer_32_33 import clock_check, replay


@dataclass
class Cohort:
    scenario: int
    ids: np.ndarray
    passes: np.ndarray
    power: np.ndarray
    times_us: np.ndarray | None
    tied: np.ndarray
    commands: dict
    menus: dict
    pair: tuple


def _legacy(scenario, split, directory):
    protocol = json.loads((HERE / "results/policies.json").read_text())["scenarios"][str(scenario)]
    passes = load_array(directory, scenario, "seq_index").astype(int)
    fit = np.isin(passes, protocol["train_pass_ids"])
    test = np.isin(passes, protocol["test_pass_ids"])
    if not np.array_equal(~fit, test) or np.any(np.diff(passes) < 0):
        raise ValueError(f"Unexpected temporal split or row order in Scenario {scenario}")
    chosen = fit if split == "fit" else test
    ids = np.flatnonzero(chosen)
    (path,) = directory.glob(f"scenario{scenario}_unit1_pwr_60ghz_1-*.npy")
    power = np.load(path, allow_pickle=False, mmap_mode="r")[ids]
    if power.shape != (len(ids), 64) or not np.isfinite(power).all() or power.min() < 0 or (power.max(axis=1) <= 0).any():
        raise ValueError(f"Unexpected incomplete legacy sweep in Scenario {scenario}")
    position = road_position(load_array(directory, scenario, "unit2_loc"), fit)[ids]
    commands, menus = {}, {}
    for method in METHODS:
        model, = (row for row in protocol[method] if row["bits"] == 2)
        menus[method] = list(model["beams_zero_based"])
        commands[method] = np.asarray(menus[method])[np.searchsorted(model["cuts"], position, side="right")]
    return Cohort(scenario, ids, passes[ids], power, None, np.zeros(len(ids), dtype=bool),
                  commands, menus, tuple(protocol["radio_pair_zero_based"]))


def _native34(split, directory):
    frozen = verify_commitment(directory, DEFAULT_OUTPUT, FREEZE_SHA)
    windows, _ = scenario34_inputs.gps_windows(directory)
    pass_ids = set(frozen[f"{split}_pass_ids"])
    eligible = [r for r in windows if r["pass_id"] in pass_ids]
    rows, power, _ = scenario34_inputs.audit_and_load(
        directory, eligible, split, freeze_sha256=FREEZE_SHA, freeze_path=DEFAULT_OUTPUT / "freeze.json")
    ids = np.array([r["id"] for r in rows], dtype=int)
    passes = np.array([r["pass_id"] for r in rows], dtype=int)
    digest = hashlib.sha256(power.astype("<f8").tobytes()).hexdigest()
    if split == "fit":
        expected = frozen["training_complete_power_sha256_float64_le"]
        if hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() != frozen["training_complete_ids_sha256"]:
            raise ValueError("Training target IDs differ from the original freeze")
    else:
        score = json.loads((DEFAULT_OUTPUT / "score/results.json").read_text())
        expected = score["scored_powers_sha256_float64_le"]
    if digest != expected:
        raise ValueError("RF vectors differ from the original Scenario 34 replay")
    metadata = clock_check.projected_records(scenario34_inputs.directory(directory) / "scenario34_dev.csv",
                                            ["index", "seq_index", "time_stamp"])
    clocks = {int(r["index"]): (int(r["seq_index"]), clock_check.utc_microseconds(r["time_stamp"]))
              for r in metadata}
    multiplicities = Counter(clocks.values())
    times = np.array([clocks[i][1] for i in ids], dtype=int)
    tied = np.array([multiplicities[clocks[i]] > 1 for i in ids])
    models = frozen["models"]
    commands = list(replay.actions(rows, models))
    names = {"equal_frequency": "equal", "learned": "learned"}
    selections = {key: np.array([a[name] for a in commands], dtype=int) for key, name in names.items()}
    menus = {key: list(models[name]["beams"]) for key, name in names.items()}
    if split == "test":
        saved = read_rows(DEFAULT_OUTPUT / "score/target_outcomes.csv")
        for r, a in zip(saved, commands, strict=True):
            if any(int(r[k]) != a[k] for k in a):
                raise ValueError(f"Original Scenario 34 action differs at target {a['id']}")
    return Cohort(34, ids, passes, power, times, tied, selections, menus, tuple(models["radio_pair"]))


def load_cohort(scenario, split, position_data, transfer_data):
    """Fit loads training RF only. Test returns exactly the original scored comparison rows."""
    if split not in ("fit", "test"):
        raise ValueError("Choose fit or test")
    if scenario == 34:
        return _native34(split, Path(transfer_data))
    if scenario not in range(2, 9):
        raise ValueError("Supported recordings are 2–8 and 34")
    return _legacy(scenario, split, Path(position_data))


def receiver_locations(position_data):
    """Group released recordings by their single, exact stationary GPS coordinate."""
    groups = {}
    for s in range(1, 10):
        coordinates = np.unique(load_array(position_data, s, "unit1_loc"), axis=0)
        if coordinates.shape != (1, 2) or not np.isfinite(coordinates).all():
            raise ValueError(f"Expected one stationary GPS coordinate in Scenario {s}")
        groups.setdefault(tuple(coordinates[0]), []).append(s)
    return [{"coordinates": list(coordinates), "scenarios": scenarios} for coordinates, scenarios in groups.items()]
