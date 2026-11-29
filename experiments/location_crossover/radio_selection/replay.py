"""Post hoc forward validation of fixed versus adaptive two-probe radio on the original cohorts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import verify_archive
from ..acquisition_tracking import cohorts, replay as original, tracker
from ..intervals import confidence_bands
from ..run import HERE, METHODS, write_csv

ORIGINAL_RESULTS = HERE / "acquisition_tracking/results"
TRACKER_FREEZE = "787c3208078d0834335345b8eff0d0d323e4e9e6adfa76dc059b3413bd47dadc"
MODES = ("fixed", *(str(depth) for depth in tracker.DEPTHS))


def sha256(path):
    return original.digest(path.read_bytes())


def original_rules():
    path = ORIGINAL_RESULTS / "freeze.json"
    if sha256(path) != TRACKER_FREEZE:
        raise ValueError("Original tracker freeze digest changed")
    record = json.loads(path.read_text())
    if record["sources_sha256"] != original.tracker_source_hashes():
        raise ValueError("Original training or cohort source digest changed")
    return record["scenarios"]


def select_mode(train, reference):
    """Refit every original fold; each startup pair is the fold's fixed candidate."""
    inputs, clock = original.tracker_args(train)
    rule = tracker.fit_tracker(*inputs, **clock)
    rule["training_ids_sha256_i64le"] = original.digest(train.ids.astype("<i8").tobytes())
    rule["training_powers_sha256_f64le"] = original.digest(train.power.astype("<f8").tobytes())
    if rule != reference or tuple(rule["startup_pair"]) != train.pair:
        raise ValueError(f"Scenario {train.scenario} training data, refit or original pair changed")
    totals = dict.fromkeys(MODES, 0)
    folds = []
    for fold in rule["folds"]:
        valid = np.isin(train.passes, fold["validation_passes"])
        powers = train.power[valid]
        threshold = powers.max(axis=1) * tracker.POWER_RATIO
        fixed_misses = int((powers[:, fold["startup_pair"]].max(axis=1) < threshold).sum())
        counts = {"fixed": fixed_misses, **fold["misses_by_depth"]}
        for mode in MODES:
            totals[mode] += counts[mode]
        folds.append({"fit_passes": fold["fit_passes"], "validation_passes": fold["validation_passes"],
                      "pair": fold["startup_pair"], "sweeps": len(powers), "misses": counts})
    return {"folds": folds, "pooled_validation_misses": totals, "mode": min(MODES, key=totals.get),
            "all_training_fixed_pair": rule["startup_pair"], "original_tracker_depth": rule["depth"]}


def freeze(args):
    rules = original_rules()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "freeze.json"
    receipt = args.output / "freeze.sha256"
    if path.exists() or receipt.exists():
        raise FileExistsError("Choose a fresh output directory or score the existing freeze")
    record = {"analysis": "Post hoc training-only radio selection at 3 dB",
              "tie_order": list(MODES), "original_tracker_freeze_sha256": TRACKER_FREEZE,
              "selection_source_sha256": sha256(Path(__file__)), "scenarios": {}}
    for sc in original.SCENARIOS:
        train = cohorts.load_cohort(sc, "fit", args.position_data, args.transfer_data)
        record["scenarios"][str(sc)] = select_mode(train, rules[str(sc)])
    original.write_json(path, record)
    digest = sha256(path)
    with receipt.open("x") as stream:
        stream.write(f"{digest}  freeze.json\n")
    return digest


def sweep_scores(cohort, rule, mode, archive):
    """Independently score commanded powers, verifying IDs, commands and miss flags by sweep."""
    if set(rule["fit_passes"]).intersection(cohort.passes) or tuple(rule["startup_pair"]) != cohort.pair:
        raise ValueError(f"Scenario {cohort.scenario} training/test pass overlap or changed pair")
    if mode != "fixed" and mode != str(rule["depth"]):
        raise ValueError("Selected adaptive mode differs from the original validation optimum")
    inputs, clock = original.tracker_args(cohort)
    trace = tracker.score_tracker(rule, *inputs, **clock)
    powers = cohort.power
    ix = np.arange(len(cohort.ids))
    cutoff = powers.max(axis=1) * tracker.POWER_RATIO
    missed = {m: powers[ix, cohort.commands[m]] < cutoff for m in METHODS}
    missed["fixed"] = powers[:, cohort.pair].max(axis=1) < cutoff
    missed["tracker"] = trace["missed"]
    missed["selected_radio"] = missed["fixed" if mode == "fixed" else "tracker"]
    rows = []
    for i, (target, old) in enumerate(zip(cohort.ids, archive, strict=True)):
        fields = {"scenario": cohort.scenario, "id": int(target), "pass_id": int(cohort.passes[i]),
                  "radio_1": cohort.pair[0], "radio_2": cohort.pair[1],
                  "tracker_1": int(trace["first"][i]), "tracker_2": int(trace["second"][i]),
                  "tracker_chosen": int(trace["chosen"][i])}
        for m in METHODS:
            fields[m + "_beam"] = int(cohort.commands[m][i])
            fields[m + "_missed"] = int(missed[m][i])
        fields.update(radio_missed=int(missed["fixed"][i]), tracker_missed=int(missed["tracker"][i]))
        if any(int(old[k]) != v for k, v in fields.items()):
            raise ValueError(f"Scenario {cohort.scenario}, sweep {target}: replay differs from archived action/outcome")
        selected = "radio" if mode == "fixed" else "tracker"
        fields.update(mode=mode, selected_1=fields[selected + "_1"], selected_2=fields[selected + "_2"],
                      selected_radio_missed=int(missed["selected_radio"][i]))
        rows.append(fields)
    pass_rows = []
    for p in np.unique(cohort.passes):
        on_pass = cohort.passes == p
        pass_rows.append(dict(scenario=cohort.scenario, pass_id=int(p), mode=mode, sweeps=int(on_pass.sum()),
                              **{m: int(flags[on_pass].sum()) for m, flags in missed.items()}))
    return rows, pass_rows


def contrasts(scenario, passes, protocol):
    sizes = np.array([p["sweeps"] for p in passes])
    differences = np.array([[p[m] - p["selected_radio"] for m in METHODS] for p in passes])
    estimate, low, high = confidence_bands(sizes, differences, protocol, scenario)
    across = dict(protocol, confidence=1 - 0.05 / len(original.SCENARIOS))
    _, low_across, high_across = confidence_bands(sizes, differences, across, scenario)
    return [dict(scenario=scenario, encoder=m, mode=passes[0]["mode"], passes=len(passes), sweeps=int(sizes.sum()),
                 gps_minus_selected_misses=int(differences[:, i].sum()), estimate_pp=100 * estimate[i],
                 simultaneous_low_pp=100 * low[i], simultaneous_high_pp=100 * high[i],
                 adjusted_low_pp=100 * low_across[i], adjusted_high_pp=100 * high_across[i])
            for i, m in enumerate(METHODS)]


def score(args, expected):
    from . import diagnostics

    path = args.output / "freeze.json"
    rules = original_rules()
    if sha256(path) != expected or (args.output / "freeze.sha256").read_text() != f"{expected}  freeze.json\n":
        raise ValueError("Selection digest differs from the pre-scoring commitment")
    record = json.loads(path.read_text())
    if record["original_tracker_freeze_sha256"] != TRACKER_FREEZE or record["selection_source_sha256"] != sha256(Path(__file__)):
        raise ValueError("Original freeze or selection implementation differs from the new freeze")
    dest = args.output / "score"
    if dest.exists():
        raise FileExistsError(f"Score output already exists at {dest}")
    protocol = json.loads((HERE / "protocol.json").read_text())
    archive = verify_archive.read_rows(ORIGINAL_RESULTS / "score/tracker_sweeps.csv")
    sweep_rows, pass_rows, intervals, summary, paired = [], [], [], [], []
    for sc in sorted(original.SCENARIOS):
        selection = record["scenarios"][str(sc)]
        cohort = cohorts.load_cohort(sc, "test", args.position_data, args.transfer_data)
        archive_rows = [r for r in archive if int(r["scenario"]) == sc]
        rows, passes = sweep_scores(cohort, rules[str(sc)], selection["mode"], archive_rows)
        sweep_rows.extend(rows)
        pass_rows.extend(passes)
        intervals.extend(contrasts(sc, passes, protocol))
        paired.append(diagnostics.evaluate(cohort, archive_rows))
        summary.append(dict(scenario=sc, validation_sweeps=sum(f["sweeps"] for f in selection["folds"]),
                            **{"validation_misses_" + m: v for m, v in selection["pooled_validation_misses"].items()},
                            mode=selection["mode"], passes=len(passes), sweeps=len(rows),
                            **{m: sum(p[m] for p in passes) for m in (*METHODS, "fixed", "tracker", "selected_radio")}))
    if len(archive) != len(sweep_rows):
        raise ValueError("Unexpected extra sweeps in the original tracker archive")
    native = HERE / "scenario34_results"
    audit = {"selection_freeze_sha256": expected, "original_tracker_freeze_sha256": TRACKER_FREEZE,
             "original_scenario34_freeze_sha256": sha256(native / "freeze.json"),
             "original_scenario34_actions_sha256": sha256(native / "actions.csv"),
             "reconciled_sweep_ids_and_outcomes": len(sweep_rows),
             "original_scenario2": verify_archive.scenario_2(), "original_scenario34": verify_archive.scenario_34(),
             "adjusted_superiority": [{"scenario": c["scenario"], "encoder": c["encoder"]} for c in intervals
                                      if c["adjusted_high_pp"] < 0]}
    with TemporaryDirectory(dir=args.output) as scratch:
        stage = Path(scratch) / "score"
        stage.mkdir()
        for name, rows in (("sweeps", sweep_rows), ("passes", pass_rows), ("contrasts", intervals), ("summary", summary)):
            write_csv(stage / f"{name}.csv", rows)
        diagnostics.write_reports(stage, paired)
        original.write_json(stage / "audit.json", audit)
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "score", "run"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--position-data", default=original.DEFAULT_DATA, type=Path)
    parser.add_argument("--transfer-data", default=original.TRANSFER_DATA, type=Path)
    parser.add_argument("--freeze-sha256", help="Selection SHA-256 from a separate freeze invocation")
    args = parser.parse_args()
    if (args.phase == "score") != bool(args.freeze_sha256):
        parser.error("Supply --freeze-sha256 exactly for a separate score invocation")
    expected = args.freeze_sha256 if args.phase == "score" else freeze(args)
    print(expected, flush=True)
    if args.phase != "freeze":
        score(args, expected)


if __name__ == "__main__":
    main()
