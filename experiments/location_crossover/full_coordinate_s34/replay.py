"""Retrospective full-coordinate, one-probe reference on Scenario 34's original GPS windows."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from baselines.location_bits import DEFAULT_DATA as POSITION
from .. import scenario34_inputs as inputs
from ..gps_model import UPSTREAM_SHA256, fit_predict
from ..intervals import confidence_bands
from ..run import HERE, write_csv
from ..scenario34_freeze import DEFAULT_OUTPUT, gps_digest, restrict_fit_power_reads, verify_commitment
from ..scenario34_gap import FREEZE_SHA
from ..transfer_32_33.clock_check import DEFAULT_DATA as NATIVE
from ..transfer_32_33.replay import digest, store_json


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def freeze(repo, native, output):
    if np.__version__ != "1.26.4" or torch.__version__ != "2.0.1+cpu":
        raise ValueError("The archived neural fit uses NumPy 1.26.4 and CPU PyTorch 2.0.1+cpu")
    previous = verify_commitment(native, DEFAULT_OUTPUT, FREEZE_SHA)
    windows, _ = inputs.gps_windows(native)
    training = [r for r in windows if r["pass_id"] in inputs.FIT_PASS_IDS]
    test = [r for r in windows if r["pass_id"] in inputs.TEST_PASS_IDS]
    for rows, split in ((training, "fit"), (test, "test")):
        if gps_digest(rows) != previous[split + "_eligible_gps_sha256"]:
            raise ValueError("Eligible GPS observations differ from the original freeze")
    # The subprocess audit hook rejects any attempt to read evaluation RF while fitting.
    opened = restrict_fit_power_reads(native, training)
    complete, power, _ = inputs.audit_and_load(native, training, "fit")
    if (len(opened) != len(training) or hashlib.sha256(power.astype("<f8").tobytes()).hexdigest()
            != previous["training_complete_power_sha256_float64_le"]):
        raise ValueError("The training RF differs from the original study")
    extension = json.loads((HERE / "full_gps_protocol.json").read_text())
    pass_ids = previous["fit_pass_ids"]
    split = 3 * len(pass_ids) // 4
    passes = np.array([r["pass_id"] for r in complete])
    fit, val = (np.flatnonzero(np.isin(passes, p)) for p in (pass_ids[:split], pass_ids[split:]))
    test_idx = len(complete) + np.arange(len(test))
    gps = np.asarray([r["gps"] for r in complete + test], dtype=np.float64)
    labels = power.argmax(axis=1)
    beams, settings = fit_predict(repo / "train_test_func.py", gps, fit, val, test_idx, labels[fit],
                                  labels[val], extension["seed"])
    actions = [dict(id=r["id"], pass_id=r["pass_id"], gps_id=r["gps_id"], lag_us=r["lag_us"],
                    beam=int(b)) for r, b in zip(test, beams, strict=True)]
    write_csv(output / "actions.csv", actions)
    store_json(output / "freeze.json", {
        "status": "Retrospective. Original Scenario 34 test outcomes were previously known.",
        "model_code_sha256": UPSTREAM_SHA256, "neural_protocol_sha256": digest(HERE / "full_gps_protocol.json"),
        "training_code_sha256": digest(HERE / "gps_model.py"), "replay_sha256": digest(Path(__file__)),
        "torch": torch.__version__, "numpy": np.__version__, "original_freeze_sha256": FREEZE_SHA,
        "inputs": "Original raw 2-D GPS at t-3 if valid, otherwise t-4. No external calibration.",
        "fit_pass_ids": pass_ids[:split], "validation_pass_ids": pass_ids[split:],
        "test_pass_ids": previous["test_pass_ids"], "fit_targets": len(fit), "validation_targets": len(val),
        "test_gps_eligible": len(test), "action_sha256": digest(output / "actions.csv"), "model": settings,
    })


def score(native, stage):
    lock = stage / "freeze.json"
    frozen = json.loads(lock.read_text())
    if digest(stage / "actions.csv") != frozen["action_sha256"]:
        raise ValueError("Neural commands changed after the freeze")
    windows, _ = inputs.gps_windows(native)
    planned = [r for r in windows if r["pass_id"] in inputs.TEST_PASS_IDS]
    cohort, power, _ = inputs.audit_and_load(native, planned, "test", freeze_path=lock, freeze_sha256=digest(lock))
    blind = json.loads((DEFAULT_OUTPUT / "score/results.json").read_text())
    if hashlib.sha256(power.astype("<f8").tobytes()).hexdigest() != blind["scored_powers_sha256_float64_le"]:
        raise ValueError("Held-out sweep powers differ from the original score")
    actions = {int(r["id"]): {k: int(v) for k, v in r.items()} for r in read_rows(stage / "actions.csv")}
    if actions.keys() != {r["id"] for r in planned}:
        raise ValueError("The staged actions do not cover the original eligible targets")
    rows = []
    for r, p, original in zip(cohort, power, read_rows(DEFAULT_OUTPUT / "score/target_outcomes.csv"), strict=True):
        a = actions[r["id"]]
        if any(a[k] != r[k] or a[k] != int(original[k]) for k in ("id", "gps_id", "pass_id", "lag_us")):
            raise ValueError("Neural and original GPS/pass records do not align")
        threshold = p.max() * 10 ** (-3 / 10)
        beams = {name: [int(original[field]) for field in cols] for name, cols in (
            ("radio", ("radio_1", "radio_2")), ("learned", ("learned",)), ("equal", ("equal",)))}
        counts = {name: int(max(p[slots]) < threshold) for name, slots in beams.items()}
        if any(v != int(original[k + "_missed"]) for k, v in counts.items()):
            raise ValueError("A swept comparator miss differs from the original score")
        received = p[a["beam"]]
        rows.append(dict(**a, peak_power=p.max(), neural_power=received, neural=int(received < threshold), **counts))
    passes = []
    policies = ("neural", "radio", "learned", "equal")
    for pid in frozen["test_pass_ids"]:
        block = [r for r in rows if r["pass_id"] == pid]
        passes.append(dict(pass_id=pid, n=len(block), **{p: sum(r[p] for r in block) for p in policies}))
    counts = np.asarray([[r[p] for p in policies] for r in passes])
    totals = counts.sum(axis=0)
    protocol = json.loads((HERE / "protocol.json").read_text())
    estimate, lo, hi = 100 * np.array(confidence_bands([r["n"] for r in passes], counts[:, :1] - counts[:, 1:],
                                                        protocol, 34))
    comparisons = [dict(comparator=c, n=len(rows), passes=len(passes), neural=int(totals[0]),
                        comparator_misses=int(totals[j + 1]), neural_minus_comparator_pp=estimate[j],
                        simultaneous_low_pp=lo[j], simultaneous_high_pp=hi[j])
                   for j, c in enumerate(policies[1:])]
    for name, records in (("sweeps", rows), ("passes", passes), ("comparison", comparisons)):
        write_csv(stage / (name + ".csv"), records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=POSITION.parent)
    parser.add_argument("--native-data", type=Path, default=NATIVE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fit_only:
        freeze(args.repo, args.native_data, args.output)
    else:
        if args.output.exists():
            raise FileExistsError(f"Choose a new output directory: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temporary:
            stage = Path(temporary) / "results"
            stage.mkdir()
            subprocess.run([sys.executable, "-m", __spec__.name, "--fit-only", "--repo", str(args.repo),
                            "--native-data", str(args.native_data), "--output", str(stage)], check=True)
            score(args.native_data, stage)
            stage.rename(args.output)
