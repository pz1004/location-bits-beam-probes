"""Register the Scenario 34 replay, fit on the first 23 passes and commit GPS-only actions."""

import argparse
import fcntl
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import scenario34_inputs as inputs
from . import scenario34_inventory as inventory
from .run import write_csv
from .transfer_32_33 import replay

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_OUTPUT = HERE / "scenario34_results"
CODE = (
    "baselines/location_bits.py", "baselines/road_segments.py",
    *(f"experiments/location_crossover/{name}" for name in (
        "scenario34_plan.md", "scenario34_inventory.py", "scenario34_inventory.json",
        "scenario34_inputs.py", "scenario34_freeze.py", "scenario34_score.py",
        "run.py", "intervals.py", "protocol.json", "pass_conditional_intervals.py",
        "transfer_asymmetry/analyze.py", "transfer_33_32/replay.py",
        "transfer_33_32/protocol.json", "transfer_32_33/replay.py",
        "transfer_32_33/clock_check.py", "transfer_32_33/protocol.json",
    )),
)


def hashes():
    return {name: replay.digest(ROOT / name) for name in CODE}


def manifest_hashes(data):
    stored = json.loads((HERE / "scenario34_inventory.json").read_text())
    paths = {inventory.clock_check.CHALLENGE_NAME: stored["challenge_sha256"],
             "34/scenario34/scenario34_dev.csv": stored["native_sha256"]}
    if any(replay.digest(data / k) != v for k, v in paths.items()):
        raise ValueError("Data manifests differ from the blind inventory")
    return paths


def register(data, output):
    source = hashes()
    manifest = manifest_hashes(data)
    output.mkdir(parents=True, exist_ok=True)
    registration = {
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "study": "Scenario 34 chronological within-recording two-bit replay",
        "plan": "experiments/location_crossover/scenario34_plan.md",
        "fit_pass_ids": sorted(inputs.FIT_PASS_IDS), "test_pass_ids": sorted(inputs.TEST_PASS_IDS),
        "code_sha256": source, "manifest_sha256": manifest,
        "bootstrap_draws": 100_000, "bootstrap_seed": 20261155,
        "family": ["learned_minus_equal", "learned_minus_radio"],
        "decision": "Learned-minus-equal upper < 0 and learned-minus-radio upper <= 0. "
                    "Apply separately to bootstrap and conservative bands.",
        "numpy": np.__version__, "python": platform.python_version(),
    }
    replay.store_json(output / "registration.json", registration)
    return replay.digest(output / "registration.json")


def restrict_fit_power_reads(data, fit_rows):
    """A process-level open hook permits only approved training RF members during fitting."""
    power_dir = (data / "34/scenario34/unit1/mmWave_data").resolve()
    allowed = {(data / "34/scenario34" / row["power_path"]).resolve() for row in fit_rows}
    if not allowed or any(p.parent != power_dir for p in allowed):
        raise ValueError("Unexpected training RF directory")
    opened = set()

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            name = args[0].decode() if isinstance(args[0], bytes) else args[0]
            if "mmwave" in name.lower() and not name.rstrip("/").lower().endswith("mmwave_data"):
                path = Path(name).resolve()
                if path not in allowed:
                    raise PermissionError("RF file outside the training allowlist")
                opened.add(path)

    sys.addaudithook(guard)
    return opened


def gps_digest(rows):
    selected = [(row["id"], row["pass_id"], row["gps_id"], row["lag_us"], row["gps"], row["power_path"])
                for row in rows]
    return hashlib.sha256(json.dumps(selected, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def freeze(data, output, expected):
    with (output / "registration.json").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return fit_registered(data, output, expected)


def fit_registered(data, output, expected):
    registration_path = output / "registration.json"
    if not expected or replay.digest(registration_path) != expected:
        raise ValueError("Provide the pre-fit registration digest")
    reg = json.loads(registration_path.read_text())
    if reg["code_sha256"] != hashes() or reg["manifest_sha256"] != manifest_hashes(data):
        raise ValueError("Registered sources or input manifests changed")
    final = output / "freeze.json"
    if final.exists():
        raise FileExistsError("Policies are already frozen for this run")
    rows, gps_audit = inputs.gps_windows(data)
    train = sorted((r for r in rows if r["pass_id"] in inputs.FIT_PASS_IDS), key=lambda r: r["id"])
    test = sorted((r for r in rows if r["pass_id"] in inputs.TEST_PASS_IDS), key=lambda r: r["id"])
    if len(train) + len(test) != len(rows):
        raise ValueError("GPS row outside the registered split")
    opened = restrict_fit_power_reads(data, train)
    complete, powers, index = inputs.audit_and_load(data, train, "fit")
    if set(r["pass_id"] for r in complete) != set(reg["fit_pass_ids"]):
        raise ValueError("Missing training pass")
    models = replay.fit(complete, powers)
    test = inputs.annotate_directions(data, test, models["projection"])
    actions = [dict(action, power_path=row["power_path"], direction=row["direction"])
               for action, row in zip(replay.actions(test, models), test, strict=True)]
    if len(opened) != len(train):
        raise ValueError("Actual RF reads disagree with the training allowlist")
    with TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        write_csv(stage / "actions.csv", actions)
        frozen = {
            "freeze_utc": datetime.now(timezone.utc).isoformat(), "registration_sha256": expected,
            "code_sha256": reg["code_sha256"], "manifest_sha256": reg["manifest_sha256"],
            "fit_pass_ids": reg["fit_pass_ids"], "test_pass_ids": reg["test_pass_ids"],
            "action_sha256": replay.digest(stage / "actions.csv"), "test_actions": len(actions),
            "fit_eligible": len(train), "fit_complete": len(complete), "training_rf_paths_opened": len(opened),
            "train_index_audit": index, "gps_audit": gps_audit,
            "fit_eligible_gps_sha256": gps_digest(train), "test_eligible_gps_sha256": gps_digest(test),
            "training_complete_ids_sha256": hashlib.sha256(np.asarray(
                [r["id"] for r in complete], dtype="<i8").tobytes()).hexdigest(),
            "training_complete_power_sha256_float64_le": hashlib.sha256(
                np.asarray(powers, dtype="<f8").tobytes()).hexdigest(),
            "models": models, "beam_index_base": 0,
        }
        replay.store_json(stage / "freeze.json", frozen)
        (stage / "actions.csv").replace(output / "actions.csv")
        # Publish the commitment only after actions are in place.
        final.hardlink_to(stage / "freeze.json")
    return replay.digest(final)


def verify_commitment(data, output, expected_sha):
    final = output / "freeze.json"
    if not expected_sha or replay.digest(final) != expected_sha:
        raise ValueError("Freeze digest differs from the announced commitment")
    frozen = json.loads(final.read_text())
    if (replay.digest(output / "registration.json") != frozen["registration_sha256"]
            or frozen["action_sha256"] != replay.digest(output / "actions.csv")
            or frozen["code_sha256"] != hashes() or frozen["manifest_sha256"] != manifest_hashes(data)):
        raise ValueError("Frozen inputs, scoring code or actions changed")
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "freeze"))
    parser.add_argument("--data", type=Path, default=inventory.clock_check.DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    if args.phase == "register":
        print(register(args.data, args.output))
    else:
        print(freeze(args.data, args.output, args.registration_sha256))


if __name__ == "__main__":
    main()
