"""Freeze and score retrospective two-bit, two-probe receivers on the original cohorts."""

import argparse
import json
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baselines.location_bits import DEFAULT_DATA, best_shortlists, load_array, road_position
from ..acquisition_tracking import cohorts, replay as tracking
from ..acquisition_tracking.tracker import POWER_RATIO
from ..all_pairs_review import beam_misses, read_rows
from ..radio_selection import replay as selection
from ..run import HERE, METHODS, write_csv
from ..scenario34_freeze import DEFAULT_OUTPUT

SCENARIOS = (2, 3, 4, 5, 6, 7, 8, 34)
COUNTS = ("guided_miss", "parent_miss", "menu_miss", "same_menu_pair_miss",
          "fixed_miss", "selected_radio_miss", "repair")
RADIO = HERE / "radio_selection/results"
TRACKED = HERE / "acquisition_tracking/results/score/tracker_sweeps.csv"


def original_hashes():
    return json.loads((HERE / "budget_radio/protocol.json").read_text())["sources_sha256"]


def fit_menu(train, method):
    # In all original two-bit maps a beam uniquely identifies a segment.
    menu = train.menus[method]
    if len(menu) != 4 or len(set(menu)) != 4:
        raise ValueError("Expected one distinct primary beam per segment")
    hits = ~beam_misses(train.power)
    ordered = sorted(menu)
    _, best = best_shortlists(hits[:, ordered])
    challengers = []
    for primary in menu:
        segment = train.commands[method] == primary
        candidates = []
        for beam in sorted(set(menu) - {primary}):
            extra = (~hits[:, primary]) & hits[:, beam]
            candidates.append(dict(beam=beam, segment_repairs=int(np.sum(segment & extra)),
                                   overall_repairs=int(np.sum(extra))))
        winner = min(candidates, key=lambda c: (-c["segment_repairs"], -c["overall_repairs"], c["beam"]))
        challengers.append(dict(primary=primary, challenger=winner["beam"],
                                segment_training_sweeps=int(segment.sum()), candidates=candidates))
    return dict(menu=menu, same_menu_pair=[ordered[i] for i in best], segments=challengers)


def eligible_actions(scenario, directory, policies):
    """Read only test GPS or previously frozen GPS commands, including incomplete RF targets."""
    if scenario == 34:
        for row in read_rows(DEFAULT_OUTPUT / "actions.csv"):
            yield int(row["id"]), int(row["pass_id"]), (int(row["equal"]), int(row["learned"]))
        return
    model = policies[str(scenario)]
    passes = load_array(directory, scenario, "seq_index").astype(int)
    fit = np.isin(passes, model["train_pass_ids"])
    ids = np.flatnonzero(np.isin(passes, model["test_pass_ids"]))
    positions = road_position(load_array(directory, scenario, "unit2_loc"), fit)[ids]
    commands = []
    for method in METHODS:
        rule, = (m for m in model[method] if m["bits"] == 2)
        bins = np.searchsorted(rule["cuts"], positions, side="right")
        commands.append(np.asarray(rule["beams_zero_based"])[bins])
    for i, primary in enumerate(zip(*commands, strict=True)):
        yield int(ids[i]), int(passes[ids[i]]), primary


def freeze(args):
    expected = original_hashes()
    # Hash only policy/command inputs during the freeze. Scoring archives are read later.
    freeze_inputs = {k: v for k, v in expected.items()
                     if k.endswith(("policies.json", "freeze.json", "actions.csv"))}
    for path, value in freeze_inputs.items():
        if selection.sha256(HERE / path) != value:
            raise ValueError(f"Changed original freeze or actions: {path}")
    args.output.mkdir(parents=True, exist_ok=False)
    policies = json.loads((HERE / "results/policies.json").read_text())["scenarios"]
    record = {"analysis": "Retrospective two-bit GPS with two measured beams per target.",
              "inference": "Two guided-minus-selected-radio contrasts, paired 100000 whole-pass draws, "
                           "within-recording max deviation and 0.05/8 across recordings. Full range below 8 passes.",
              "original_policy_digests": freeze_inputs, "source_sha256": selection.sha256(Path(__file__)),
              "scenarios": {}}
    actions = []
    for sc in SCENARIOS:
        train = cohorts.load_cohort(sc, "fit", args.position_data, args.transfer_data)
        models = {m: fit_menu(train, m) for m in METHODS}
        record["scenarios"][str(sc)] = dict(training_passes=np.unique(train.passes).tolist(),
                                            training_sweeps=len(train.ids), models=models)
        for target, pid, commands in eligible_actions(sc, args.position_data, policies):
            if pid in record["scenarios"][str(sc)]["training_passes"]:
                raise ValueError("Training and evaluation passes overlap")
            for method, beam in zip(METHODS, commands, strict=True):
                model = models[method]
                segment = model["menu"].index(beam)
                second = model["segments"][segment]["challenger"]
                actions.append(dict(scenario=sc, id=target, pass_id=pid, encoder=method, segment=segment + 1,
                                    first=int(beam), second=second, control_1=model["same_menu_pair"][0],
                                    control_2=model["same_menu_pair"][1]))
    write_csv(args.output / "actions.csv", actions)
    record["actions_sha256"] = selection.sha256(args.output / "actions.csv")
    tracking.write_json(args.output / "freeze.json", record)
    digest = selection.sha256(args.output / "freeze.json")
    (args.output / "freeze.sha256").write_text(f"{digest}  freeze.json\n")
    return digest


def target_rows(cohort, method, actions, tracked, selected):
    """Recompute each outcome from complete powers and reconcile by target ID."""
    rows = []
    for i, (target, pid) in enumerate(zip(cohort.ids, cohort.passes, strict=True)):
        a = actions[int(target), method]
        r = selected[int(target)]
        old = tracked[int(target)]
        if not (int(pid) == int(a["pass_id"]) == int(old["pass_id"]) == int(r["pass_id"])):
            raise ValueError(f"Pass mismatch at {cohort.scenario}/{target}")
        first, second, control1, control2 = (int(a[k]) for k in ("first", "second", "control_1", "control_2"))
        if (first != cohort.commands[method][i] or first != cohort.menus[method][int(a["segment"]) - 1]
                or first == second or second not in cohort.menus[method]):
            raise ValueError(f"Invalid committed pair at {cohort.scenario}/{target}")
        selected_pair = [int(r["selected_1"]), int(r["selected_2"])]
        power = cohort.power[i]
        peak = power.max()
        cutoff = peak * POWER_RATIO
        parent = power[first]
        guided = max(parent, power[second])
        menu = power[cohort.menus[method]].max()
        same_menu = max(power[control1], power[control2])
        fixed = power[list(cohort.pair)].max()
        radio = power[selected_pair].max()
        sources = (guided, parent, menu, same_menu, fixed, radio)
        counts = {k: int(v < cutoff) for k, v in zip(COUNTS[:-1], sources, strict=True)}
        counts["repair"] = counts["parent_miss"] - counts["guided_miss"]
        if (counts["guided_miss"] < counts["menu_miss"]
                or counts["repair"] not in (0, 1)
                or counts["repair"] > int(old[f"{method}_wrong_choice"])
                or counts["parent_miss"] != int(old[f"{method}_missed"])
                or counts["menu_miss"] != int(old[f"{method}_menu_missed"])
                or counts["fixed_miss"] != int(r["radio_missed"])
                or counts["selected_radio_miss"] != int(r["selected_radio_missed"])):
            raise ValueError(f"Changed original outcome or invalid repair at {cohort.scenario}/{target}")
        rows.append(dict(**a, fixed_1=cohort.pair[0], fixed_2=cohort.pair[1],
                         selected_1=selected_pair[0], selected_2=selected_pair[1], peak_power=float(peak),
                         first_power=float(parent), second_power=float(power[second]), guided_power=float(guided),
                         menu_power=float(menu), same_menu_pair_power=float(same_menu),
                         fixed_power=float(fixed), selected_radio_power=float(radio), **counts))
    return rows


def summarize(rows, fields):
    def key(r):
        return tuple(r[k] for k in fields)

    totals = []
    for group, stream in groupby(sorted(rows, key=key), key):
        group_rows = list(stream)
        totals.append(dict(zip(fields, group, strict=True), sweeps=len(group_rows),
                           **{k: sum(r[k] for r in group_rows) for k in COUNTS}))
    return totals


def score(args, digest):
    folder = args.output
    if selection.sha256(folder / "freeze.json") != digest:
        raise ValueError("Incorrect guided-policy freeze digest")
    record = json.loads((folder / "freeze.json").read_text())
    if (selection.sha256(folder / "actions.csv") != record["actions_sha256"]
            or selection.sha256(Path(__file__)) != record["source_sha256"]):
        raise ValueError("Frozen guided actions or implementation changed")
    for name, value in original_hashes().items():
        if selection.sha256(HERE / name) != value:
            raise ValueError(f"Changed original study input: {name}")
    original_rules = selection.original_rules()
    radio_fit = json.loads((RADIO / "freeze.json").read_text())["scenarios"]
    action_rows = read_rows(folder / "actions.csv")
    tracked_rows = read_rows(TRACKED)
    radio_rows = read_rows(RADIO / "score/sweeps.csv")
    sweeps = []
    for sc in SCENARIOS:
        cohort = cohorts.load_cohort(sc, "test", args.position_data, args.transfer_data)
        actions = {(int(r["id"]), r["encoder"]): r for r in action_rows if int(r["scenario"]) == sc}
        tracked = {int(r["id"]): r for r in tracked_rows if int(r["scenario"]) == sc}
        selected = {int(r["id"]): r for r in radio_rows if int(r["scenario"]) == sc}
        if set(cohort.ids) != tracked.keys() or tracked.keys() != selected.keys():
            raise ValueError("Original common cohort differs")
        # Reproduce the radio comparator with its complete original state/reset schedule.
        replay, _ = selection.sweep_scores(cohort, original_rules[str(sc)], radio_fit[str(sc)]["mode"],
                                           [tracked[int(i)] for i in cohort.ids])
        if any(any(str(v) != selected[r["id"]][k] for k, v in r.items()) for r in replay):
            raise ValueError(f"Selected radio replay differs in Scenario {sc}")
        for method in METHODS:
            sweeps.extend(target_rows(cohort, method, actions, tracked, selected))
    if len(sweeps) != 2 * 4159 or len(action_rows) - len(sweeps) != 2 * 4:
        raise ValueError("Expected 4,159 scored targets and four additional GPS-eligible targets")
    return sweeps


def score_files(args, digest):
    target_names = ["sweeps.csv", "passes.csv", "summary.csv"]
    if any((args.output / name).exists() for name in target_names):
        raise FileExistsError("Score files already exist; choose a fresh output")
    sweeps = score(args, digest)
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        write_csv(stage / "sweeps.csv", sweeps)
        write_csv(stage / "passes.csv", summarize(sweeps, ("scenario", "pass_id", "encoder")))
        write_csv(stage / "summary.csv", summarize(sweeps, ("scenario", "encoder")))
        for name in target_names:
            (stage / name).rename(args.output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "score", "run"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--position-data", default=DEFAULT_DATA, type=Path)
    parser.add_argument("--transfer-data", default=tracking.TRANSFER_DATA, type=Path)
    parser.add_argument("--freeze-sha256")
    args = parser.parse_args()
    if (args.phase == "score") != bool(args.freeze_sha256):
        parser.error("Supply --freeze-sha256 only for separate scoring")
    digest = args.freeze_sha256 if args.phase == "score" else freeze(args)
    print(f"{digest}  freeze.json", flush=True)
    if args.phase != "freeze":
        score_files(args, digest)
        from .inference import write_reports
        write_reports(args.output, args.output / "inference")


if __name__ == "__main__":
    main()
