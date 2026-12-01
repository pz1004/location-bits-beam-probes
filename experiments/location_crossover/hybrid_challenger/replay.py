"""Fit matched zero-bit priorities, freeze, then replay two-probe challenger policies."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baselines.location_bits import DEFAULT_DATA
from ..acquisition_tracking import replay as tracking
from ..acquisition_tracking.cohorts import load_cohort
from ..acquisition_tracking.tracker import POWER_RATIO
from ..all_pairs_review import read_rows
from ..guided_probes import replay as guided
from ..radio_selection import replay as selection
from ..run import HERE, METHODS, write_csv
from . import analysis, policy


LOCAL = Path(__file__).resolve().parent
GUIDED = HERE / "guided_probes/results"
TRACKER = HERE / "acquisition_tracking/results/score/tracker_sweeps.csv"
SELECTED = HERE / "radio_selection/results/score/sweeps.csv"


def implementation_hashes():
    paths = ("protocol.json", "policy.py", "analysis.py", "replay.py")
    return {name: selection.sha256(LOCAL / name) for name in paths}


def freeze(args):
    spec = json.loads((LOCAL / "protocol.json").read_text())
    rules = selection.original_rules()
    path = GUIDED / "freeze.json"
    if selection.sha256(path) != spec["guided_freeze_sha256"]:
        raise ValueError("The guided table freeze changed")
    parent = json.loads(path.read_text())
    if parent["actions_sha256"] != selection.sha256(GUIDED / "actions.csv"):
        raise ValueError("The frozen GPS priorities changed")
    for name, digest in parent["original_policy_digests"].items():
        if selection.sha256(HERE / name) != digest:
            raise ValueError(f"Original rule or action file changed: {name}")
    record = dict(protocol=spec, implementation_sha256=implementation_hashes(),
                  original_freezes_and_actions_sha256=parent["original_policy_digests"],
                  guided_actions_sha256=parent["actions_sha256"], scenarios={})
    for sc in spec["scenarios"]:
        train = load_cohort(sc, "fit", args.position_data, args.transfer_data)
        old = rules[str(sc)]
        hashes = {"training_ids_sha256_i64le": tracking.digest(train.ids.astype("<i8").tobytes()),
                  "training_powers_sha256_f64le": tracking.digest(train.power.astype("<f8").tobytes())}
        if (tuple(old["startup_pair"]) != train.pair or any(old[k] != v for k, v in hashes.items())
                or np.unique(train.passes).tolist() != old["fit_passes"]):
            raise ValueError(f"Original training cohort changed in Scenario {sc}")
        starts = policy.reset_reasons(train, old["gap_threshold_us"])
        models = {}
        for method in METHODS:
            table = parent["scenarios"][str(sc)]["models"][method]
            model = policy.fit_control(train, starts, table["menu"])
            model["priorities_by_segment"] = [[s["primary"], s["challenger"]] for s in table["segments"]]
            if table["menu"] != train.menus[method]:
                raise ValueError("Original segment menu changed")
            models[method] = model
        record["scenarios"][str(sc)] = dict(startup_pair=list(train.pair), gap_us=old["gap_threshold_us"],
                                            training_passes=old["fit_passes"], training_sweeps=len(train.ids),
                                            training_restarts=int(np.count_nonzero(starts)), **hashes, models=models)
    args.output.mkdir(parents=True, exist_ok=False)
    tracking.write_json(args.output / "freeze.json", record)
    digest = selection.sha256(args.output / "freeze.json")
    (args.output / "freeze.sha256").write_text(f"{digest}  freeze.json\n")
    return digest


def align(rows, cohort):
    indexed = {int(r["id"]): r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != set(cohort.ids):
        raise ValueError(f"Different target IDs in Scenario {cohort.scenario}")
    aligned = [indexed[int(i)] for i in cohort.ids]
    if any(int(r["pass_id"]) != p for r, p in zip(aligned, cohort.passes, strict=True)):
        raise ValueError("Different held-out pass assignments")
    return aligned


def score_method(cohort, method, starts, saved, gps_actions, selected_rows, model):
    n = len(cohort.ids)
    segment = np.array([int(r["segment"]) for r in gps_actions])
    orders = np.asarray(model["priorities_by_segment"])[segment - 1]
    committed = np.asarray([[int(r["first"]), int(r["second"])] for r in gps_actions])
    if (not np.array_equal(orders, committed) or not np.array_equal(orders[:, 0], cohort.commands[method])
            or np.any(orders[:, 0] == orders[:, 1])):
        raise ValueError("GPS priorities differ from the frozen guided commands")
    priorities = {"hybrid": orders, "matched": policy.repeat_order(model["order"], n)}
    traces, audits = {}, []
    for arm, rank in priorities.items():
        result = policy.run_trace(cohort.pair, starts, rank, cohort.power)
        traces[arm] = result
        checks = policy.verify_trace(cohort.pair, starts, rank, cohort.power, result)
        audits.append(dict(scenario=cohort.scenario, encoder=method, arm=arm, **checks))
    peaks = cohort.power.max(axis=1)
    rows = []
    for i, (reference, radio) in enumerate(zip(saved, selected_rows, strict=True)):
        ra, rb = int(radio["selected_1"]), int(radio["selected_2"])
        retained_radio = float(max(cohort.power[i, ra], cohort.power[i, rb]))
        peak = float(peaks[i])
        cutoff = POWER_RATIO * peak
        if (ra != int(reference["selected_1"]) or rb != int(reference["selected_2"])
                or retained_radio != float(reference["selected_radio_power"]) or peak != float(reference["peak_power"])
                or (retained_radio < cutoff) != int(reference["selected_radio_miss"])
                or (retained_radio < cutoff) != int(radio["selected_radio_missed"])
                or orders[i].tolist() != [int(reference["first"]), int(reference["second"])]):
            raise ValueError(f"Original comparator or guided command differs at {cohort.scenario}/{cohort.ids[i]}")
        row = dict(scenario=cohort.scenario, id=int(cohort.ids[i]), pass_id=int(cohort.passes[i]), encoder=method,
                   reset_reason=starts[i], segment=segment[i], priority_1=orders[i, 0], priority_2=orders[i, 1],
                   peak_power=peak)
        for arm, (commands, winners, retained) in traces.items():
            a, b = commands[i]
            row.update({arm+"_1": a, arm+"_2": b, arm+"_winner": winners[i],
                        arm+"_power": retained[i], arm+"_miss": int(retained[i] < cutoff)})
        row.update(selected_1=ra, selected_2=rb, selected_power=retained_radio,
                   selected_miss=int(retained_radio < cutoff))
        rows.append(row)
    return rows, audits


def score(args, digest):
    frozen = args.output / "freeze.json"
    if digest != selection.sha256(frozen):
        raise ValueError("Incorrect hybrid freeze digest")
    fit = json.loads(frozen.read_text())
    if implementation_hashes() != fit["implementation_sha256"]:
        raise ValueError("Implementation or protocol changed after freeze")
    checksums = guided.original_hashes() | {
        "guided_probes/results/freeze.json": fit["protocol"]["guided_freeze_sha256"],
        "guided_probes/results/actions.csv": fit["guided_actions_sha256"],
        "guided_probes/results/sweeps.csv": json.loads((HERE / "receiver_comparison/results/methods.json")
                                                       .read_text())["source_sha256"],
    }
    for name, expected in checksums.items():
        if selection.sha256(HERE / name) != expected:
            raise ValueError(f"Source changed: {name}")
    original = selection.original_rules()
    modes = json.loads((HERE / "radio_selection/results/freeze.json").read_text())["scenarios"]
    gps, ref, tr, se = [read_rows(p) for p in (GUIDED/"actions.csv", GUIDED/"sweeps.csv", TRACKER, SELECTED)]
    sweeps, checks = [], []
    for sc in fit["protocol"]["scenarios"]:
        cohort = load_cohort(sc, "test", args.position_data, args.transfer_data)
        rule = fit["scenarios"][str(sc)]
        if np.intersect1d(cohort.passes, rule["training_passes"]).size or list(cohort.pair) != rule["startup_pair"]:
            raise ValueError("Training/test overlap or changed startup pair")
        starts = policy.reset_reasons(cohort, rule["gap_us"])
        tracked_rows = align([r for r in tr if int(r["scenario"]) == sc], cohort)
        selected_rows = align([r for r in se if int(r["scenario"]) == sc], cohort)
        scored_radio, _ = selection.sweep_scores(cohort, original[str(sc)], modes[str(sc)]["mode"], tracked_rows)
        if any(any(str(v) != saved[k] for k, v in scored.items())
               for scored, saved in zip(scored_radio, selected_rows, strict=True)):
            raise ValueError("External radio policy disagrees with the archived selection")
        if starts.tolist() != [r["reset_reason"] for r in tracked_rows]:
            raise ValueError("Reset schedule differs from original tracker")
        ids = set(cohort.ids)
        for method in METHODS:
            a = [r for r in gps if int(r["scenario"]) == sc and r["encoder"] == method]
            if len(a) - len(ids) != (4 if sc == 34 else 0):
                raise ValueError("Unexpected GPS eligibility count")
            actions = align([r for r in a if int(r["id"]) in ids], cohort)
            saved = align([r for r in ref if int(r["scenario"]) == sc and r["encoder"] == method], cohort)
            rows, audits = score_method(cohort, method, starts, saved, actions, selected_rows, rule["models"][method])
            sweeps.extend(rows)
            checks.extend(audits)
    if len(sweeps) != 2 * 4159 or sum(a["episodes"] for a in checks) != 4 * 112:
        raise ValueError("Unexpected common comparison cohort or restart count")
    return sweeps, dict(freeze_sha256=digest, reconciled_sources_sha256=checksums, verified_traces=checks)


def write_scores(args, digest):
    # Stage all outputs together, keeping the saved pre-scoring freeze available for a retry.
    names = ("sweeps", "passes", "summary", "contrasts", "pass_deletions", "pooled")
    paths = [n + ".csv" for n in names] + ["audit.json"]
    if any((args.output / p).exists() for p in paths):
        raise FileExistsError("A score file already exists; choose a fresh output directory")
    with TemporaryDirectory(dir=args.output) as temporary:
        stage = Path(temporary)
        rows, audit = score(args, digest)
        write_csv(stage / "sweeps.csv", rows)
        analysis.reports(rows, stage)
        tracking.write_json(stage / "audit.json", audit)
        for p in paths:
            (stage / p).rename(args.output / p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("run", "freeze", "score"), default="run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer-data", type=Path, default=tracking.TRANSFER_DATA)
    parser.add_argument("--freeze-sha256")
    args = parser.parse_args()
    if (args.phase == "score") != bool(args.freeze_sha256):
        parser.error("Supply --freeze-sha256 for a separate score phase only.")
    digest = args.freeze_sha256 if args.phase == "score" else freeze(args)
    print(f"{digest}  freeze.json", flush=True)
    if args.phase != "freeze":
        write_scores(args, digest)


if __name__ == "__main__":
    main()
