"""Freeze the training-only tracker rules and replay the retrospective WPC comparisons."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


from baselines.location_bits import DEFAULT_DATA
from .. import verify_archive
from ..run import HERE
from ..transfer_32_33.clock_check import DEFAULT_DATA as TRANSFER_DATA
from . import cohorts, tracker

SCENARIOS = (2, 34, 3, 4, 5, 6, 7, 8)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def tracker_source_hashes():
    return {p.name: digest(p.read_bytes()) for p in
            [Path(tracker.__file__), Path(cohorts.__file__), HERE.parent.parent / "baselines/location_bits.py"]}


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=1, allow_nan=False)
        stream.write("\n")


def tracker_args(cohort):
    return (cohort.power, cohort.ids, cohort.passes), {"times_us": cohort.times_us, "tied": cohort.tied}


def freeze(args):
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / "freeze.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists. Use score for a saved freeze or a new output directory.")
    record = {
        "analysis": "Retrospective action-restricted tracker. Four chronological training blocks. "
                    "Three expanding validation folds. Primary endpoint is a strict 3 dB miss.",
        "sources_sha256": tracker_source_hashes(),
        "scenarios": {},
    }
    for s in SCENARIOS:
        train = cohorts.load_cohort(s, "fit", args.position_data, args.transfer_data)
        inputs, clock = tracker_args(train)
        rule = tracker.fit_tracker(*inputs, **clock)
        if tuple(rule["startup_pair"]) != train.pair:
            raise ValueError(f"Fitted startup pair differs from original in Scenario {s}")
        rule["training_ids_sha256_i64le"] = digest(train.ids.astype("<i8").tobytes())
        rule["training_powers_sha256_f64le"] = digest(train.power.astype("<f8").tobytes())
        record["scenarios"][str(s)] = rule
    write_json(path, record)
    return digest(path.read_bytes())


def location_review(position_data):
    groups = cohorts.receiver_locations(position_data)
    design_shared = {s for g in groups if {1, 9}.intersection(g["scenarios"])
                     for s in g["scenarios"] if s in range(2, 9)}
    remaining = sorted(set(range(2, 9)) - design_shared)
    with (HERE / "all_pairs_review.csv").open() as stream:
        wins = [int(r["scenario"]) for r in csv.DictReader(stream) if int(r["scenario"]) in remaining
                and all(int(r[f"min_pair_minus_{m}_misses"]) > 0 for m in ("equal_frequency", "learned"))]
    with (HERE / "familywise_review.csv").open() as stream:
        matches = [r for r in csv.DictReader(stream) if int(r["scenario"]) in remaining
                   and r["seven_scenario_demonstrated_bits"] != ">4"]
    n = sum(bool(set(range(2, 9)).intersection(g["scenarios"])) for g in groups)
    if (n, sorted(design_shared), wins, matches) != (6, [2, 8], [5, 6], []):
        raise ValueError("Location sensitivity differs from archived recordings")
    return {"gps_coordinate_groups": groups, "distinct_coordinates_in_2_to_8": n,
            "test_recordings_sharing_design_coordinates": sorted(design_shared),
            "remaining_recordings": remaining, "both_encoders_beat_all_fixed_pairs": wins,
            "seven_recording_adjusted_matches_among_remaining": matches}


def score(args, expected):
    from .lag import analyze_lags
    from .report import scenario_report, write_reports

    raw = (args.output / "freeze.json").read_bytes()
    if digest(raw) != expected:
        raise ValueError("Tracker freeze digest differs from the pre-scoring digest")
    record = json.loads(raw)
    if record["sources_sha256"] != tracker_source_hashes():
        raise ValueError("Tracker or cohort implementation differs from the freeze")
    dest = args.output / "score"
    if dest.exists():
        raise FileExistsError(f"Scoring output already exists at {dest}")
    with TemporaryDirectory(dir=args.output) as scratch:
        stage = Path(scratch) / "score"
        stage.mkdir()
        reports = []
        checks = {}
        for s in SCENARIOS:
            cohort = cohorts.load_cohort(s, "test", args.position_data, args.transfer_data)
            rule = record["scenarios"][str(s)]
            if tuple(rule["startup_pair"]) != cohort.pair or set(rule["fit_passes"]).intersection(cohort.passes):
                raise ValueError(f"Unexpected pair or pass membership in Scenario {s}")
            inputs, clock = tracker_args(cohort)
            trace = tracker.score_tracker(rule, *inputs, **clock)
            checks[str(s)] = tracker.verify_tracker(rule, *inputs, **clock)
            reports.append(scenario_report(cohort, trace))
            if s == 34:
                analyze_lags(args.transfer_data, cohort, stage)
        write_reports(stage, reports)
        write_json(stage / "audit.json", {
            "freeze_sha256": expected, "tracker_checks": checks,
            "receiver_location_review": location_review(args.position_data),
            "original_scenario_2": verify_archive.scenario_2(),
            "original_scenario_34": verify_archive.scenario_34(),
        })
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "score", "run"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--position-data", type=Path, default=DEFAULT_DATA,
                        help="Upstream Gathered_data_DEV directory")
    parser.add_argument("--transfer-data", type=Path, default=TRANSFER_DATA,
                        help="DeepSense transfer cache containing the challenge CSV and 34/scenario34")
    parser.add_argument("--freeze-sha256", help="Required for a separate score invocation")
    args = parser.parse_args()
    if (args.phase == "score") != bool(args.freeze_sha256):
        parser.error("--freeze-sha256 must be supplied exactly for the score phase")
    expected = args.freeze_sha256 if args.phase == "score" else freeze(args)
    print(expected, flush=True)
    if args.phase != "freeze":
        score(args, expected)


if __name__ == "__main__":
    main()
