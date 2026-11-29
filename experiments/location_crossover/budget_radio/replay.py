"""Replay frozen 0–4-bit GPS maps against the validation-selected radio receiver."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baselines.location_bits import DEFAULT_DATA, load_array, road_position
from ..acquisition_tracking import cohorts, replay as tracking, tracker
from ..radio_selection import replay as selection
from ..run import HERE, METHODS, write_csv
from ..verify_archive import read_rows
from .inference import analyze


FOLDER = Path(__file__).parent
RADIO = HERE / "radio_selection/results"


def verified_sources(plan):
    for path, expected in plan["sources_sha256"].items():
        if selection.sha256(HERE / path) != expected:
            raise ValueError(f"Source digest mismatch for {path}")
    protocol = json.loads((HERE / "protocol.json").read_text())
    models = json.loads((HERE / "results/policies.json").read_text())
    radio = json.loads((RADIO / "freeze.json").read_text())
    if (radio["selection_source_sha256"] != selection.sha256(Path(selection.__file__))
            or models["protocol_sha256"] != plan["sources_sha256"]["protocol.json"]
            or plan["cohorts"] != protocol["scenarios"] or plan["budgets"] != protocol["bits"]):
        raise ValueError("Frozen sources or original study design changed")
    return protocol, models["scenarios"], radio["scenarios"], selection.original_rules()


def scenario_rows(rows, scenario):
    return [r for r in rows if int(r["scenario"]) == scenario]


def id_key(row):
    return tuple(int(row[k]) for k in ("scenario", "pass_id", "id"))


def index_sweeps(rows):
    indexed = {id_key(r): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate sweep keys")
    return indexed


def decode_gps(directory, scenario, policy, cohort):
    passes = load_array(directory, scenario, "seq_index").astype(int)
    fit = np.isin(passes, policy["train_pass_ids"])
    positions = road_position(load_array(directory, scenario, "unit2_loc"), fit)[cohort.ids]
    commands, misses = {}, {}
    peak = cohort.power.max(axis=1)
    for method in METHODS:
        for model in policy[method]:
            name = f"{method}_{model['bits']}"
            bins = np.searchsorted(model["cuts"], positions, side="right")
            beams = np.array(model["beams_zero_based"])[bins]
            commands[name] = beams
            misses[name] = cohort.power[np.arange(len(beams)), beams] < peak * tracker.POWER_RATIO
        np.testing.assert_array_equal(commands[f"{method}_2"], cohort.commands[method])
    np.testing.assert_array_equal(commands["equal_frequency_0"], commands["learned_0"])
    return commands, misses


def phase(row, previous_pass):
    if int(row["pass_id"]) != previous_pass:
        if not int(row["startup"]):
            raise ValueError("First scored target in pass did not start a radio episode")
        return "pass_start"
    return "within_pass_reset" if int(row["startup"]) else "continuation"


def score_scenario(directory, scenario, policy, radio_mode, rule, track_rows, selected_rows, historical_passes):
    cohort = cohorts.load_cohort(scenario, "test", directory, None)
    track_by_id = index_sweeps(track_rows)
    selected_by_id = index_sweeps(selected_rows)
    ordered = [(scenario, int(p), int(i)) for p, i in zip(cohort.passes, cohort.ids, strict=True)]
    if set(ordered) != track_by_id.keys() or set(ordered) != selected_by_id.keys():
        raise ValueError(f"Scenario {scenario} evaluation targets differ from the original archives")
    # Replay radio once in time order. Its two actions at each target are shared by every budget.
    rows, _ = selection.sweep_scores(cohort, rule, radio_mode, [track_by_id[k] for k in ordered])
    commands, misses = decode_gps(directory, scenario, policy, cohort)
    records = []
    previous_pass = None
    for i, r in enumerate(rows):
        k = id_key(r)
        if any(str(value) != selected_by_id[k][name] for name, value in r.items()):
            raise ValueError(f"Selected radio replay disagrees at {k}")
        detail = track_by_id[k]
        record = {name: r[name] for name in ("scenario", "id", "pass_id", "mode", "radio_1", "radio_2",
                                              "selected_1", "selected_2")}
        record.update(phase=phase(detail, previous_pass), reset_reason=detail["reset_reason"],
                      fixed=r["radio_missed"], selected_radio=r["selected_radio_missed"])
        for name in commands:
            record[name + "_beam"] = int(commands[name][i])
            record[name] = int(misses[name][i])
        records.append(record)
        previous_pass = r["pass_id"]
    by_pass = {int(r["pass_id"]): r for r in historical_passes}
    if set(by_pass) != set(policy["test_pass_ids"]) or len(by_pass) != len(historical_passes):
        raise ValueError("Archived GPS passes and frozen chronological split differ")
    pass_rows = []
    for pid in policy["test_pass_ids"]:
        subset = [r for r in records if r["pass_id"] == pid]
        counts = {k: sum(r[k] for r in subset) for k in ("fixed", "selected_radio", *commands)}
        row = dict(scenario=scenario, pass_id=pid, mode=radio_mode, sweeps=len(subset), **counts)
        historical = by_pass[pid]
        if (len(subset) != int(historical["frames"]) or counts["fixed"] != int(historical["radio"])
                or any(counts[name] != int(historical[name]) for name in commands)):
            raise ValueError(f"Archived per-pass misses differ in scenario {scenario}, pass {pid}")
        pass_rows.append(row)
    return records, pass_rows


def phase_counts(rows, budgets):
    results = []
    for phase_name in ("pass_start", "within_pass_reset", "continuation"):
        subset = [r for r in rows if r["phase"] == phase_name]
        for m in METHODS:
            for b in budgets:
                results.append(dict(scenario=rows[0]["scenario"], phase=phase_name, encoder=m, bits=b,
                                    passes=len({r["pass_id"] for r in subset}), sweeps=len(subset),
                                    gps=sum(r[f"{m}_{b}"] for r in subset),
                                    fixed=sum(r["fixed"] for r in subset),
                                    selected_radio=sum(r["selected_radio"] for r in subset)))
    return results


def phase34(track_rows, selected_rows):
    """Supply archived two-bit counts only; first target in pass takes precedence over reset flags."""
    selected = index_sweeps(selected_rows)
    if index_sweeps(track_rows).keys() != selected.keys():
        raise ValueError("Scenario 34 phase records differ between the two archives")
    previous_pass = None
    rows = []
    for r in track_rows:
        entry = selected[id_key(r)]
        flags = {name: int(r[name + "_missed"]) for name in (*METHODS, "radio")}
        if any(v != int(entry[k + "_missed"]) for k, v in flags.items()):
            raise ValueError("Scenario 34 archived outcomes differ")
        rows.append(dict(scenario=34, pass_id=int(r["pass_id"]), phase=phase(r, previous_pass),
                         fixed=flags["radio"], selected_radio=int(entry["selected_radio_missed"]),
                         equal_frequency_2=flags["equal_frequency"], learned_2=flags["learned"]))
        previous_pass = int(r["pass_id"])
    return phase_counts(rows, [2])


def run(directory, output):
    if output.exists():
        raise FileExistsError(f"Choose a fresh results directory, {output} exists")
    plan = json.loads((FOLDER / "protocol.json").read_text())
    protocol, models, selections, rules = verified_sources(plan)
    hist = read_rows(HERE / "results/pass_misses.csv")
    fixed = read_rows(HERE / "results/crossovers.csv")
    family = read_rows(HERE / "familywise_review.csv")
    track = read_rows(selection.ORIGINAL_RESULTS / "score/tracker_sweeps.csv")
    selected = read_rows(RADIO / "score/sweeps.csv")
    tables = {name: [] for name in ("sweeps", "passes", "phases", "contrasts", "crossovers")}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        for sc in plan["cohorts"]:
            name = str(sc)
            records, passes = score_scenario(directory, sc, models[name], selections[name]["mode"], rules[name],
                                             scenario_rows(track, sc), scenario_rows(selected, sc),
                                             scenario_rows(hist, sc))
            fixed_row, = scenario_rows(fixed, sc)
            summary, contrasts, exact = analyze(passes, protocol, fixed_row,
                                                {r["method"]: r for r in scenario_rows(family, sc)})
            if exact is not None:
                tracking.write_json(stage / "scenario2_exact_bootstrap.json", exact)
            tables["sweeps"].extend(records)
            tables["passes"].extend(passes)
            tables["phases"].extend(phase_counts(records, protocol["bits"]))
            tables["contrasts"].extend(contrasts)
            tables["crossovers"].extend(summary)
        tables["phases"].extend(phase34(scenario_rows(track, 34), scenario_rows(selected, 34)))
        for name, rows in tables.items():
            write_csv(stage / f"{name}.csv", rows)
        tracking.write_json(stage / "audit.json", {
            "analysis_protocol_sha256": selection.sha256(FOLDER / "protocol.json"),
            "input_digests_verified": plan["sources_sha256"],
            "reconciled_sweeps_2_to_8": len(tables["sweeps"]),
            "reconciled_passes_2_to_8": len(tables["passes"]),
            "scenario34_budget_inference": False,
            "result_digests": {p.name: selection.sha256(p) for p in sorted(stage.iterdir())}})
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position-data", default=DEFAULT_DATA, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.position_data, args.output)
    print(f"Wrote archived-policy budget comparison to {args.output}")


if __name__ == "__main__":
    main()
