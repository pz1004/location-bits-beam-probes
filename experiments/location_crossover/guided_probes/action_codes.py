"""Recode every frozen guided map by its distinct unordered probe pairs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..acquisition_tracking.replay import write_json
from ..acquisition_tracking.tracker import POWER_RATIO
from ..all_pairs_review import read_rows
from ..radio_selection.replay import sha256
from ..run import HERE, METHODS, write_csv
from .replay import SCENARIOS


RESULTS = HERE / "guided_probes/results"


def codebooks(results):
    checksum, name = (results / "freeze.sha256").read_text().split()
    if name != "freeze.json" or sha256(results / name) != checksum:
        raise ValueError("Guided-policy freeze digest differs")
    freeze = json.loads((results / name).read_text())
    if sha256(results / "actions.csv") != freeze["actions_sha256"]:
        raise ValueError("Original guided commands differ")
    maps = []
    for scenario in SCENARIOS:
        for method in METHODS:
            model = freeze["scenarios"][str(scenario)]["models"][method]
            pairs = [tuple(sorted((s["primary"], s["challenger"]))) for s in model["segments"]]
            if len(pairs) != 4 or any(a == b for a, b in pairs):
                raise ValueError(f"Expected four two-probe segments in Scenario {scenario}, {method}")
            decoder = sorted(set(pairs))
            maps.append(dict(scenario=scenario, encoder=method, distinct_pairs=len(decoder),
                             bits=(len(decoder) - 1).bit_length(), decoder=decoder,
                             segment_codes=[decoder.index(pair) for pair in pairs]))
    return dict(guided_freeze_sha256=checksum, guided_actions_sha256=freeze["actions_sha256"],
                maps=maps)


def encode_actions(results, books):
    maps = {(m["scenario"], m["encoder"]): m for m in books["maps"]}
    commands = {}
    for row in read_rows(results / "actions.csv"):
        scenario, target, segment = (int(row[k]) for k in ("scenario", "id", "segment"))
        method = row["encoder"]
        key = scenario, method, target
        rule = maps[scenario, method]
        if key in commands or not 1 <= segment <= len(rule["segment_codes"]):
            raise ValueError(f"Duplicate command or unknown segment at {key}")
        code = rule["segment_codes"][segment - 1]
        a, b = rule["decoder"][code]
        if (a, b) != tuple(sorted((int(row["first"]), int(row["second"])))):
            raise ValueError(f"Changed probe set at {key}")
        commands[key] = dict(scenario=scenario, encoder=method, id=target, pass_id=int(row["pass_id"]),
                             segment=segment, code=code, beam_a=a, beam_b=b)
    return commands


def score_codes(results, commands):
    radio = read_rows(HERE / "radio_selection/results/score/sweeps.csv")
    expected = {(int(r["scenario"]), method, int(r["id"])): int(r["pass_id"])
                for r in radio for method in METHODS}
    if len(expected) != len(radio) * len(METHODS):
        raise ValueError("Duplicate validation-selected radio target")
    scored = []
    for row in read_rows(results / "sweeps.csv"):
        key = int(row["scenario"]), row["encoder"], int(row["id"])
        command = commands[key]
        pid = int(row["pass_id"])
        if (expected.pop(key) != pid or command["pass_id"] != pid
                or command["segment"] != int(row["segment"])):
            raise ValueError(f"Scored pass or segment differs at {key}")
        powers = {int(row["first"]): float(row["first_power"]), int(row["second"]): float(row["second_power"])}
        power = max(powers[command["beam_a"]], powers[command["beam_b"]])
        missed = int(power < float(row["peak_power"]) * POWER_RATIO)
        if power != float(row["guided_power"]) or missed != int(row["guided_miss"]):
            raise ValueError(f"Changed retained power or 3 dB outcome at {key}")
        scored.append(dict(**command, retained_power=power, missed=missed))
    if expected:
        raise ValueError("Coded sweep archive does not contain the complete scored cohort")
    return scored


def audit(results, output):
    # Define the encoder and decoder for every segment before opening held-out powers.
    books = codebooks(results)
    commands = encode_actions(results, books)
    scored = score_codes(results, commands)
    refs = {int(r["scenario"]): r for r in read_rows(HERE / "all_pairs_review.csv")}
    summaries = []
    for rule in books["maps"]:
        scenario, method = rule["scenario"], rule["encoder"]
        rows = [r for r in scored if r["scenario"] == scenario and r["encoder"] == method]
        passes = len({r["pass_id"] for r in rows})
        ref = refs[scenario]
        if (len(rows), passes, int(ref["pairs_evaluated"])) != (int(ref["sweeps"]), int(ref["passes"]), 2016):
            raise ValueError(f"Fixed-pair enumeration has a different cohort in Scenario {scenario}")
        misses = sum(r["missed"] for r in rows)
        best = int(ref["min_pair_misses"])
        summaries.append(dict(scenario=scenario, encoder=method, distinct_pairs=rule["distinct_pairs"],
                              bits=rule["bits"], passes=passes, sweeps=len(rows), recoded_misses=misses,
                              best_fixed_pair_misses=best, fewer_misses_than_best_fixed_pair=best - misses))
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "recoding"
        stage.mkdir()
        write_json(stage / "codebooks.json", books)
        write_csv(stage / "summary.csv", summaries)
        write_csv(stage / "coded_sweeps.csv", scored)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="Original guided replay directory")
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for codebooks and outcomes")
    args = parser.parse_args()
    audit(args.results, args.output)
