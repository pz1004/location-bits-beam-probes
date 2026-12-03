"""Post hoc 0–6-bit replay on the original Scenario 34 earlier-GPS cohort."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import scenario34_inputs as inputs
from ..intervals import confidence_bands
from ..run import HERE, fit_equal_frequency, write_csv
from ..scenario34_freeze import DEFAULT_OUTPUT, gps_digest, restrict_fit_power_reads, verify_commitment
from ..scenario34_gap import FREEZE_SHA
from ..transfer_32_33 import replay as forward
from ..transfer_32_33.clock_check import DEFAULT_DATA
from ..verify_archive import read_rows
from . import cells, segments

BUDGETS = range(7)
ENCODERS = ("equal_frequency", "learned", "cells")
RADIOS = ("fixed_radio", "radio_tracker")
KEY = ("id", "pass_id", "gps_id", "lag_us")
NEURAL = HERE / "full_coordinate_s34/results"
RADIO = HERE / "radio_selection/results"
THRESHOLD = 10 ** (-3 / 10)


def array_digest(values, dtype):
    return hashlib.sha256(np.asarray(values, dtype=dtype).tobytes()).hexdigest()


def freeze(native, output):
    original = verify_commitment(native, DEFAULT_OUTPUT, FREEZE_SHA)
    windows, _ = inputs.gps_windows(native)
    training = [r for r in windows if r["pass_id"] in inputs.FIT_PASS_IDS]
    test = [r for r in windows if r["pass_id"] in inputs.TEST_PASS_IDS]
    for side, rows in (("fit", training), ("test", test)):
        if gps_digest(rows) != original[side + "_eligible_gps_sha256"]:
            raise ValueError("Eligible GPS or ordering differs from the blind study")

    # The guard remains active for this subprocess's entire lifetime.
    opened = restrict_fit_power_reads(native, training)
    complete, powers, _ = inputs.audit_and_load(native, training, "fit")
    ids = [r["id"] for r in complete]
    if (len(opened) != len(training) or array_digest(ids, "<i8") != original["training_complete_ids_sha256"]
            or array_digest(powers, "<f8") != original["training_complete_power_sha256_float64_le"]):
        raise ValueError("Training RF or IDs differ from the original fit")
    models = forward.fit(complete, powers)
    if models != original["models"]:
        raise ValueError("Training did not reproduce the blind projection, two-bit maps and fixed pair")
    train_x = forward.road_coordinates(complete, models["projection"])
    test_x = forward.road_coordinates(test, models["projection"])
    train_gps = np.asarray([r["gps"] for r in complete])
    test_gps = np.asarray([r["gps"] for r in test])
    covered = powers >= powers.max(axis=1, keepdims=True) * THRESHOLD
    best = int(covered.sum(axis=0).argmax())
    learned = segments.learned_maps(train_x, covered)
    actions = [{k: row[k] for k in KEY} for row in test]
    maps = {}
    for bits in BUDGETS:
        equal = fit_equal_frequency(train_x, covered, bits, best)
        for method, (cuts, beams) in (("equal_frequency", equal), ("learned", learned[bits])):
            name = f"{method}_{bits}"
            maps[name] = {"cuts": cuts.tolist(), "beams": beams.tolist()}
            for action, beam in zip(actions, beams[np.searchsorted(cuts, test_x, side="right")], strict=True):
                action[name] = int(beam)
        name = f"cells_{bits}"
        maps[name] = cells.fit_cells(train_gps, covered, bits)
        for action, beam in zip(actions, cells.decode_cells(test_gps, maps[name]), strict=True):
            action[name] = int(beam)

    for a, blind in zip(actions, read_rows(DEFAULT_OUTPUT / "actions.csv"), strict=True):
        if (any(a[k] != int(blind[k]) for k in KEY) or a["equal_frequency_2"] != int(blind["equal"])
                or a["learned_2"] != int(blind["learned"])):
            raise ValueError("Eligible targets or blind commands differ at two bits")
        if not all(a[f"{m}_0"] == best for m in ENCODERS):
            raise ValueError("Zero bits must produce the same best training beam for all maps")
    write_csv(output / "actions.csv", actions)
    forward.store_json(output / "freeze.json", {
        "status": "Retrospective on the previously scored Scenario 34 test cohort.",
        "gps": "Use valid t-3 GPS, otherwise valid t-4, under the original timing and pass rules.",
        "cohort": {"fit_passes": list(inputs.FIT_PASS_IDS), "test_passes": list(inputs.TEST_PASS_IDS),
                   "fit_eligible": len(training), "fit_complete": len(complete), "test_eligible": len(test)},
        "training_complete_power_sha256_float64_le": array_digest(powers, "<f8"),
        "source_sha256": {p.name: forward.digest(p) for p in
                          (Path(__file__), Path(segments.__file__), Path(cells.__file__))},
        "original_blind_freeze_sha256": FREEZE_SHA, "action_sha256": forward.digest(output / "actions.csv"),
        "projection": models["projection"], "fixed_radio": models["radio_pair"], "maps": maps,
        "intervals": "Post hoc common-width two-sided 95% paired whole-pass bootstrap over three encoders, "
                     "seven budgets and two radio comparators (42 contrasts); 100000 shared draws, seed 20261155.",
    })


def score(native, output, freeze_sha):
    lock = output / "freeze.json"
    freeze_record = json.loads(lock.read_text())
    if (forward.digest(lock) != freeze_sha
            or forward.digest(output / "actions.csv") != freeze_record["action_sha256"]):
        raise ValueError("Payload actions changed after freeze")
    windows, _ = inputs.gps_windows(native)
    test = [r for r in windows if r["pass_id"] in inputs.TEST_PASS_IDS]
    cohort, powers, _ = inputs.audit_and_load(native, test, "test", freeze_path=lock, freeze_sha256=freeze_sha)
    blind = json.loads((DEFAULT_OUTPUT / "score/results.json").read_text())
    if array_digest(powers, "<f8") != blind["scored_powers_sha256_float64_le"]:
        raise ValueError("Evaluation RF differs from the original complete sweeps")
    actions = {int(r["id"]): {k: int(v) for k, v in r.items()} for r in read_rows(output / "actions.csv")}
    if len(actions) != len(test) or set(actions) != {r["id"] for r in test}:
        raise ValueError("Frozen actions and eligible IDs differ")
    neural_freeze = json.loads((NEURAL / "freeze.json").read_text())
    if forward.digest(NEURAL / "actions.csv") != neural_freeze["action_sha256"]:
        raise ValueError("Full-coordinate comparator actions differ from its freeze")
    neural_actions = {int(r["id"]): r for r in read_rows(NEURAL / "actions.csv")}
    archive = read_rows(DEFAULT_OUTPUT / "score/target_outcomes.csv")
    selected = {int(r["id"]): r for r in read_rows(RADIO / "score/sweeps.csv") if int(r["scenario"]) == 34}
    if set(selected) != {r["id"] for r in cohort}:
        raise ValueError("Validation-selected radio and the original cohort differ")
    names = list(freeze_record["maps"])
    sweeps = []
    for r, p, blind_row, neural in zip(cohort, powers, archive, read_rows(NEURAL / "sweeps.csv"), strict=True):
        idx = r["id"]
        a, radio = actions[idx], selected[idx]
        neural_action = neural_actions[idx]
        if (any(r[k] != a[k] or r[k] != int(blind_row[k]) or r[k] != int(neural[k])
                or r[k] != int(neural_action[k]) for k in KEY) or int(radio["pass_id"]) != r["pass_id"]):
            raise ValueError(f"Comparator actions do not refer to the same GPS target at {idx}")
        cut = p.max() * THRESHOLD
        row = {k: r[k] for k in KEY}
        row.update({name: int(p[a[name]] < cut) for name in names})
        fixed = [int(blind_row[k]) for k in ("radio_1", "radio_2")]
        tracker = [int(radio[k]) for k in ("selected_1", "selected_2")]
        neural_beam = int(neural_action["beam"])
        if fixed != freeze_record["fixed_radio"] or int(radio["mode"]) != 63 or neural_beam != int(neural["beam"]):
            raise ValueError("A comparator differs from its frozen command")
        row.update(fixed_radio=int(max(p[fixed]) < cut), radio_tracker=int(max(p[tracker]) < cut),
                   full_coordinate=int(p[neural_beam] < cut))
        if (row["fixed_radio"] != int(blind_row["radio_missed"]) or row["fixed_radio"] != int(radio["radio_missed"])
                or row["radio_tracker"] != int(radio["selected_radio_missed"])
                or row["full_coordinate"] != int(neural["neural"])
                or row["learned_2"] != int(blind_row["learned_missed"])
                or row["equal_frequency_2"] != int(blind_row["equal_missed"])):
            raise ValueError(f"An archived miss indicator differs at {idx}")
        sweeps.append(row)
    passes = []
    policies = [*names, *RADIOS, "full_coordinate"]
    for pid in inputs.TEST_PASS_IDS:
        block = [r for r in sweeps if r["pass_id"] == pid]
        passes.append({"pass_id": pid, "n": len(block), **{k: sum(r[k] for r in block) for k in policies}})
    totals = {k: sum(r[k] for r in passes) for k in policies}
    summary = []
    contrasts = []
    for m in ENCODERS:
        for b in BUDGETS:
            name = f"{m}_{b}"
            beams = freeze_record["maps"][name]["beams"]
            summary.append(dict(encoder=m, bits=b, n=len(sweeps), passes=len(passes), misses=totals[name],
                                regions=len(beams), distinct_menu_beams=len(set(beams)),
                                distinct_scored_beams=len({actions[r["id"]][name] for r in sweeps}),
                                **{k: totals[k] for k in (*RADIOS, "full_coordinate")}))
            contrasts.extend((name, c) for c in RADIOS)
    differences = np.array([[p[name] - p[c] for name, c in contrasts] for p in passes])
    protocol = json.loads((HERE / "protocol.json").read_text())
    stats = 100 * np.asarray(confidence_bands([p["n"] for p in passes], differences, protocol, 34))
    bands = []
    for j, (name, c) in enumerate(contrasts):
        method, bits = name.rsplit("_", 1)
        bands.append(dict(encoder=method, bits=bits, comparator=c, sweeps=len(sweeps), passes=len(passes),
                          gps_misses=totals[name], comparator_misses=totals[c],
                          difference_pp=stats[0, j], simultaneous_low_pp=stats[1, j],
                          simultaneous_high_pp=stats[2, j]))
    for name, rows in (("sweeps", sweeps), ("passes", passes), ("summary", summary), ("contrasts", bands)):
        write_csv(output / (name + ".csv"), rows)


def run(native, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "results"
        stage.mkdir()
        subprocess.run([sys.executable, "-m", __spec__.name, "--fit-only", "--native-data", str(native),
                        "--output", str(stage)], check=True)
        score(native, stage, forward.digest(stage / "freeze.json"))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fit_only:
        freeze(args.native_data, args.output)
    else:
        run(args.native_data, args.output)
