"""Freeze the full-23 history rule and replay its commands on the final eight passes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import scenario34_freeze as parent
from .. import scenario34_inputs as inputs
from ..run import write_csv
from ..scenario34_finer import run as finer
from ..scenario34_finer.unknown_gap import indexed_rows
from ..scenario34_history import run as history
from ..transfer_32_33 import replay
from .features import add_features
from .summarize import summarize

HERE = Path(__file__).resolve().parent
PARENT = parent.DEFAULT_OUTPUT


def source_hashes():
    return {str(path.relative_to(HERE.parent)): replay.digest(path) for path in (
        HERE / "run.py", HERE / "summarize.py", HERE / "features.py", HERE / "protocol.json",
        history.HERE / "run.py", history.HERE / "features.py", history.HERE / "summarize.py",
        history.HERE / "protocol.json", finer.HERE / "run.py", finer.HERE / "protocol.json")}


def annotate(data, rows, models):
    directions = inputs.annotate_directions(data, rows, models["projection"])
    coords = replay.road_coordinates(directions, models["projection"])
    segments = np.searchsorted(models["learned"]["cuts"], coords, side="right") + 1
    return [dict(r, position=float(x), segment=int(s)) for r, x, s in zip(directions, coords, segments, strict=True)]


def unknown_s4(rows):
    return [r for r in rows if r["segment"] == 4 and r["direction"] == "unknown"]


def freeze(data, stage):
    inherited = parent.verify_commitment(data, PARENT, history.PARENT_SHA)
    if (replay.digest(history.HERE / "protocol.json") != history.PROTOCOL_SHA
            or replay.digest(finer.HERE / "protocol.json") != finer.PROTOCOL_SHA):
        raise ValueError("The previous history or finer-GPS protocol has changed")
    for module in (history, finer):
        audit = json.loads((module.HERE / "results/summary.json").read_text())["audit"]
        if any(replay.digest(module.HERE / name) != sha for name, sha in audit["source_sha256"].items()):
            raise ValueError("Archived fitter differs from the development replay")
    models = inherited["models"]
    windows, _ = inputs.gps_windows(data)
    train = [r for r in windows if r["pass_id"] in inputs.FIT_PASS_IDS]
    test = [r for r in windows if r["pass_id"] in inputs.TEST_PASS_IDS]
    if (parent.gps_digest(train) != inherited["fit_eligible_gps_sha256"]
            or parent.gps_digest(test) != inherited["test_eligible_gps_sha256"]):
        raise ValueError("Earlier-GPS cohorts differ from the parent freeze")
    opened = parent.restrict_fit_power_reads(data, train)
    train = annotate(data, train, models)
    complete, powers, _ = inputs.audit_and_load(data, train, "fit")
    power_sha = hashlib.sha256(powers.astype("<f8").tobytes()).hexdigest()
    ids_sha = hashlib.sha256(np.asarray([r["id"] for r in complete], dtype="<i8").tobytes()).hexdigest()
    if (len(opened) != len(train) or ids_sha != inherited["training_complete_ids_sha256"]
            or power_sha != inherited["training_complete_power_sha256_float64_le"]):
        raise ValueError("Complete training cases or powers differ from the original fit")
    targets = add_features(data, unknown_s4(annotate(data, test, models)), models["projection"])
    raw_plans, fold = finer.predict(complete, powers, train, targets, models)
    if fold["radio_pair"] != models["radio_pair"]:
        raise ValueError("Radio pair differs from the archived full-23 pair")
    fine_plans = {r["id"]: r for r in raw_plans}
    learning = history.add_features(data, unknown_s4(complete), models["projection"])
    hit_by_id = {r["id"]: {b: int(hit[b]) for b in (24, 40)} for r, hit in
                 zip(complete, finer.successful_beams(powers), strict=True)}
    plans, rules = history.predict(fold, [dict(r, hits=hit_by_id[r["id"]]) for r in learning], targets, fine_plans)
    original = indexed_rows(PARENT / "actions.csv")
    for p, t in zip(plans, targets, strict=True):
        a = original[p["id"]]
        if (a["direction"] != "unknown" or int(a["learned"]) != models["learned"]["beams"][3]
                or a["power_path"] != t["power_path"] or int(a["gps_id"]) != p["gps_id"]):
            raise ValueError("Archived parent action differs from the held-out GPS target")
        p.update(original=int(a["learned"]), power_path=t["power_path"])
    write_csv(stage / "actions.csv", plans)
    record = {"parent_sha256": history.PARENT_SHA, "source_sha256": source_hashes(),
              "actions_sha256": replay.digest(stage / "actions.csv"), "eligible_subgroup": len(plans),
              "train_passes": list(inputs.FIT_PASS_IDS), "test_passes": list(inputs.TEST_PASS_IDS),
              "gps_eligible_train": len(train), "complete_train": len(complete),
              "complete_unknown_s4_train": len(learning), "power_sha256": power_sha,
              "menu": models["learned"]["beams"], "fine_gps": fold, "history_rules": rules}
    replay.store_json(stage / "freeze.json", record)


def score(data, run, expected, stage):
    path = run / "freeze.json"
    if not expected or replay.digest(path) != expected:
        raise ValueError("Scoring requires the announced freeze digest")
    frozen = json.loads(path.read_text())
    if (source_hashes() != frozen["source_sha256"]
            or replay.digest(run / "actions.csv") != frozen["actions_sha256"]):
        raise ValueError("Scoring code or frozen predictions changed")
    actions = list(indexed_rows(run / "actions.csv").values())
    for r in actions:
        for k in ("id", "pass_id", "gps_id", "lag_us", "bin", "n_prior_times", "original",
                  "frozen", "availability", "history", "radio_1", "radio_2"):
            r[k] = int(r[k])
    retained, powers, audit = inputs.audit_and_load(data, actions, "test", freeze_path=path, freeze_sha256=expected)
    with (PARENT / "gap_sweeps.csv").open(newline="") as stream:
        masks = {int(r["target_id"]): r for r in csv.DictReader(stream)}
    eligible_ids = {r["id"] for r in actions}
    if len(retained) != 267 or {r["id"] for r in retained} != (masks.keys() & eligible_ids):
        raise ValueError("Complete cohort differs from the 267 archived subgroup targets")
    rows = []
    for r, hit in zip(retained, finer.successful_beams(powers), strict=True):
        old = masks[r["id"]]
        menu_hits = {b for b in frozen["menu"] if hit[b]}
        if (menu_hits != set(map(int, old["successful_learned_beams"].split()))
                or int(old["radio_missed"]) != int(not hit[[r["radio_1"], r["radio_2"]]].any())
                or (int(old["gps_id"]), int(old["pass_id"]), int(old["learned_segment"])) !=
                (r["gps_id"], r["pass_id"], 4)):
            raise ValueError("Native powers disagree with the archived outcomes")
        misses = {k + "_miss": int(not hit[r[k]]) for k in ("original", "frozen", "history", "availability")}
        rows.append(dict(r, **misses, radio_miss=int(old["radio_missed"])))
    write_csv(stage / "outcomes.csv", rows)
    result = summarize(rows, frozen["test_passes"])
    result["audit"] = {"freeze_sha256": expected, "actions_sha256": frozen["actions_sha256"], "rf": audit}
    replay.store_json(stage / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "score"))
    parser.add_argument("--data", type=Path, default=replay.DEFAULT_DATA)
    parser.add_argument("--run", type=Path, default=HERE / "results")
    parser.add_argument("--freeze-sha256")
    args = parser.parse_args()
    destination = args.run if args.phase == "freeze" else args.run / "score"
    if destination.exists():
        raise FileExistsError(f"Completed results already exist: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        if args.phase == "freeze":
            freeze(args.data, stage)
        else:
            score(args.data, args.run, args.freeze_sha256, stage)
        stage.rename(destination)
    if args.phase == "freeze":
        print(replay.digest(destination / "freeze.json"))
