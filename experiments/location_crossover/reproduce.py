"""Verify the manuscript archive offline, or refit the NumPy analyses on public measurements."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import scenario34_freeze
from .acquisition_tracking.replay import tracker_source_hashes
from .guided_probes.recode import check_recoding
from .run import HERE
from .scenario34_history_holdout.review_control import verify_control
from .transfer_32_33.replay import digest
from .verify_archive import scenario_2, scenario_34


def read_json(path):
    return json.loads(path.read_bytes())


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Replay differs from archive: {label}")


def check_hashes(base, expected):
    for name, checksum in expected.items():
        require_equal(digest(base / name), checksum, name)


def verify_freezes():
    blind = HERE / "scenario34_results"
    registered = read_json(blind / "registration.json")
    frozen = read_json(blind / "freeze.json")
    require_equal(scenario34_freeze.hashes(), registered["code_sha256"], "blind registration sources")
    require_equal(frozen["code_sha256"], registered["code_sha256"], "blind fit sources")
    require_equal(digest(blind / "registration.json"), frozen["registration_sha256"], "registration")
    check_hashes(blind, read_json(blind / "independent_check.json")["input_sha256"])
    tracker = read_json(HERE / "acquisition_tracking/results/freeze.json")
    require_equal(tracker_source_hashes(), tracker["sources_sha256"], "tracker sources")
    for analysis in ("radio_selection", "guided_probes"):
        folder = HERE / analysis
        checksum, name = (folder / "results/freeze.sha256").read_text().split()
        require_equal(name, "freeze.json", analysis)
        check_hashes(folder / "results", {name: checksum})
    selected = read_json(HERE / "radio_selection/results/freeze.json")
    check_hashes(HERE, {"radio_selection/replay.py": selected["selection_source_sha256"],
                        "acquisition_tracking/results/freeze.json": selected["original_tracker_freeze_sha256"]})
    guided = read_json(HERE / "guided_probes/results/freeze.json")
    check_hashes(HERE, guided["original_policy_digests"])
    check_hashes(HERE / "guided_probes", {"replay.py": guided["source_sha256"],
                                          "results/actions.csv": guided["actions_sha256"]})
    budget = read_json(HERE / "budget_radio/protocol.json")
    check_hashes(HERE, budget["sources_sha256"])
    budget_audit = read_json(HERE / "budget_radio/results/audit.json")
    check_hashes(HERE / "budget_radio", {"protocol.json": budget_audit["analysis_protocol_sha256"]})
    check_hashes(HERE / "budget_radio/results", budget_audit["result_digests"])
    calibrated = read_json(HERE / "calibration_control/results/freeze.json")
    check_hashes(HERE, {"calibration_control/protocol.json": calibrated["protocol_sha256"],
                        "calibration_control/results/actions.csv": calibrated["actions_sha256"],
                        "calibrated_segments_results/policies.json": calibrated["calibrated_maps_sha256"],
                        "results/policies.json": calibrated["raw_maps_sha256"]})
    history = read_json(HERE / "scenario34_history_holdout/results/freeze.json")
    check_hashes(HERE, history["source_sha256"])
    for direction in ("transfer_32_33", "transfer_33_32"):
        archive = HERE / direction / "results"
        check_hashes(archive, {"freeze.json": read_json(archive / "results.json")["freeze_sha256"],
                               "actions.csv": read_json(archive / "freeze.json")["action_sha256"]})


def verify_camera_coverage():
    geometry = HERE / "geometry_pilot/results"
    audit = read_json(geometry / "epoch_direction_review.json")
    inputs = audit["frozen_input_sha256"]
    primary_path = HERE / "transfer_matched/results/pairs.csv"
    camera_path = geometry / "camera_pairs.csv"
    for path, name in ((primary_path, "primary"), (camera_path, "camera")):
        require_equal(digest(path), inputs[name], path.name)
    keys = ("id32", "id33", "pass32", "pass33", "direction")
    with primary_path.open(newline="") as f:
        primary = {tuple(r[k] for k in keys) for r in csv.DictReader(f) if r["design"] == "primary"}
    with camera_path.open(newline="") as f:
        visible = {tuple(r[k] for k in keys) for r in csv.DictReader(f)}
    require_equal((len(primary), len(visible), visible.issubset(primary)), (727, 71, True),
                  "camera coverage of the matched transfer pairs")


def run(module, *args):
    subprocess.run([sys.executable, "-m", f"{__package__}.{module}", *map(str, args)], check=True)


def compare_files(actual, archived):
    if archived.is_dir():
        sources = {p.relative_to(archived) for p in archived.rglob("*") if p.is_file()}
        generated = {p.relative_to(actual) for p in actual.rglob("*") if p.is_file()}
        require_equal(generated, sources, f"files in {archived.relative_to(HERE)}")
        for name in sorted(sources):
            compare_files(actual / name, archived / name)
    else:
        require_equal(actual.read_bytes(), archived.read_bytes(), archived.relative_to(HERE))


def replay(work, module, archive, *args):
    output = work / module
    run(module, *args, "--output", output)
    compare_files(output, HERE / archive)


def archive_checks(work):
    verify_freezes()
    verify_camera_coverage()
    primary = scenario_2()
    blind = scenario_34()
    print(f"Scenario 2: equal-frequency {primary['equal_frequency']['two_bit_misses']}, "
          f"learned {primary['learned']['two_bit_misses']}, fixed {primary['radio_misses']} / {primary['sweeps']}.")
    print(f"Scenario 34: {blind['misses']} / {blind['sweeps']}. Both simultaneous interval families verified.")
    replay(work, "familywise_review", "familywise_review.csv")
    replay(work, "guided_probes.inference", "guided_probes/results/inference")
    replay(work, "loss_distributions.replay", "loss_distributions/results")
    replay(work, "guided_probes.action_codes", "guided_probes/recoding_results")
    replay(work, "receiver_comparison.replay", "receiver_comparison/results")
    replay(work, "recording_profiles.replay", "recording_profiles/results")
    replay(work, "recording_selectivity.replay", "recording_selectivity/results")
    replay(work, "pass_sensitivity.replay", "pass_sensitivity/results")
    run("full_coordinate_s34.verify")
    run("scenario34_payload.verify")
    run("recorded_row_lags.verify")
    replay(work, "transfer_asymmetry.pass_weight_sensitivity", "transfer_asymmetry/results/pass_weight_sensitivity.csv")
    replay(work, "power_correction.replay", "power_correction/results", "--archived-features")
    run("hybrid_challenger.verify")
    recoded = check_recoding()
    require_equal(recoded, read_json(HERE / "guided_probes/scenario8_recoding.json"), "one-bit guided recoding")
    control = verify_control()
    saved = read_json(HERE / "scenario34_history_holdout/results/reviewer_checks.json")
    require_equal(control, saved["post_hoc_beam_40_control"], "history versus beam 40")
    print("Verified frozen records, transfer weights, guided and hybrid contrasts, all 16 action codes, "
          "power-correction sensitivity, paired losses, profile-stratified outcomes and rank associations, "
          "site sensitivities, and Scenario 34 history control.")


def fresh_blind(work, data):
    output = work / "blind"
    archive = HERE / "scenario34_results"
    replay(work, "scenario34_inventory", "scenario34_inventory.json", "--data", data)
    common = ("--data", data, "--output", output)
    run("scenario34_freeze", "register", *common)
    run("scenario34_freeze", "freeze", *common, "--registration-sha256", digest(output / "registration.json"))
    run("scenario34_score", *common, "--freeze-sha256", digest(output / "freeze.json"))
    for name in ("actions.csv", "score/target_outcomes.csv", "score/pass_misses.csv"):
        compare_files(output / name, archive / name)
    # The scorer verifies this run's digest chain. Compare the scientific fields
    # with the historical run, allowing fresh receipt times and their dependent hashes.
    for name, metadata in (("registration.json", ("registered_utc", "python")),
                           ("freeze.json", ("freeze_utc", "registration_sha256")),
                           ("score/results.json", ("score_utc", "freeze_sha256"))):
        actual, saved = read_json(output / name), read_json(archive / name)
        for key in metadata:
            del actual[key], saved[key]
        require_equal(actual, saved, name)


def transfer_checks(work, data):
    for direction in ("transfer_32_33", "transfer_33_32"):
        archive = HERE / direction / "results"
        output = work / direction
        output.mkdir()
        saved = read_json(archive / "results.json")
        for name in ("freeze.json", "actions.csv"):
            shutil.copyfile(archive / name, output / name)
        run(f"{direction}.replay", "score", "--data", data, "--output", output,
            "--freeze-sha256", saved["freeze_sha256"])
        compare_files(output / "pass_misses.csv", archive / "pass_misses.csv")
        actual = read_json(output / "results.json")
        del actual["score_utc"], saved["score_utc"]
        require_equal(actual, saved, direction)
    print("Both cross-recording scores and simultaneous intervals match the original freezes.")


def measurement_checks(work, position, native, native_zip):
    shared = ("--position-data", position, "--transfer-data", native)
    replay(work, "run", "results", "--data", position)
    fresh_blind(work, native)
    replay(work, "scenario34_payload.replay", "scenario34_payload/results", "--native-data", native)
    replay(work, "all_pairs_review", "all_pairs_review.csv", *shared)
    replay(work, "recording_profiles.replay", "recording_profiles/results",
           "--measurements", position, native)
    for module in ("acquisition_tracking", "radio_selection", "guided_probes"):
        replay(work, f"{module}.replay", f"{module}/results", "run", *shared)
    replay(work / "refitted", "guided_probes.action_codes", "guided_probes/recoding_results",
           "--results", work / "guided_probes.replay")
    replay(work / "refitted", "receiver_comparison.replay", "receiver_comparison/results",
           "--sweeps", work / "guided_probes.replay/sweeps.csv")
    replay(work, "hybrid_challenger.replay", "hybrid_challenger/results", *shared)
    replay(work / "refitted", "recording_selectivity.replay", "recording_selectivity/results", "--inputs",
           work / "recording_profiles.replay/sweeps.csv", work / "guided_probes.replay/sweeps.csv",
           work / "hybrid_challenger.replay/sweeps.csv")
    replay(work / "refitted", "power_correction.replay", "power_correction/results", *shared)
    replay(work, "budget_radio.replay", "budget_radio/results", "--position-data", position)
    replay(work, "calibrated_segments", "calibrated_segments_results", "--data", position)
    replay(work, "calibration_control.replay", "calibration_control/results", "--data", position)
    replay(work, "native_split_sensitivity.replay", "native_split_sensitivity/results",
           "--position-data", position, "--native", native_zip)
    replay(work, "recorded_gps_lag.replay", "recorded_gps_lag/results",
           "--position-data", position, "--native-zip", native_zip)
    replay(work, "recorded_row_lags.replay", "recorded_row_lags/results", "--position-data", position)
    run("full_coordinate_s34.verify", "--native-data", native)
    diagnostics = work / "diagnostics"
    run("followup_diagnostics.replay", *shared, "--output", diagnostics)
    run("followup_diagnostics.scenario2_clock", "--position-data", position, "--native-zip", native_zip,
        "--output", diagnostics)
    compare_files(diagnostics, HERE / "followup_diagnostics/results")
    replay(work, "scenario34_coverage_review", "scenario34_coverage_review.json")
    replay(work, "scenario34_history_holdout.reviewer_checks", "scenario34_history_holdout/results/reviewer_checks.json",
           "--data", native)
    print("Measurement replays agree with the archive.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", nargs=3, type=Path,
                        metavar=("POSITION_DIR", "NATIVE_DIR", "SCENARIO2_ZIP"),
                        help="Also run the NumPy replays on locally supplied upstream measurements.")
    parser.add_argument("--transfer-data", type=Path, metavar="NATIVE_DIR",
                        help="Also score the original 32↔33 transfer freezes on native measurements.")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="location-bits-replay-") as scratch:
        work = Path(scratch)
        archive_checks(work)
        if args.measurements:
            measurement_checks(work, *args.measurements)
        if args.transfer_data:
            transfer_checks(work, args.transfer_data)


if __name__ == "__main__":
    main()
