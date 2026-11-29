"""Describe the losses of the frozen two-bit GPS and two-probe radio commands."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..run import write_csv


STUDY = Path(__file__).resolve().parents[1]
TRACKING = STUDY / "acquisition_tracking/results/score"
SELECTION = STUDY / "radio_selection/results/score"
POLICIES = ("equal_frequency", "learned", "fixed", "selected_radio")
THRESHOLDS = (1, 3, 6)


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def by_target(rows):
    indexed = {(int(r["scenario"]), int(r["id"])): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate scenario and target ID")
    return indexed


def summarize(losses):
    median, p90, p95 = np.quantile(losses, [0.5, 0.9, 0.95], method="linear")
    return dict(sweeps=len(losses), mean_db=float(np.mean(losses)), median_db=float(median),
                p90_db=float(p90), p95_db=float(p95), max_db=float(np.max(losses)),
                **{f"misses_{t}db": int(np.count_nonzero(losses > t)) for t in THRESHOLDS})


def exceedance(scenario, policy, losses):
    ordered = np.sort(losses)
    knots = np.unique(np.r_[0, THRESHOLDS, ordered])
    counts = len(ordered) - np.searchsorted(ordered, knots, side="right")
    return [dict(scenario=scenario, policy=policy, threshold_db=float(threshold),
                 exceedances=int(count), sweeps=len(ordered))
            for threshold, count in zip(knots, counts)]


def read_frozen_powers():
    sweep_powers = by_target(read_rows(TRACKING / "tracker_sweeps.csv"))
    selection = by_target(read_rows(SELECTION / "sweeps.csv"))
    if sweep_powers.keys() != selection.keys():
        raise ValueError("Different target IDs for selections and measured powers")
    rows = []
    for key, powers in sweep_powers.items():
        selected = selection[key]
        mode = selected["mode"]
        radio_source = "radio" if mode == "fixed" else "tracker"
        if mode not in ("fixed", "1", "4", "63"):
            raise ValueError(f"Unknown radio mode {mode}")
        command_fields = ("pass_id", "equal_frequency_beam", "learned_beam",
                          "radio_1", "radio_2", "tracker_1", "tracker_2")
        if (any(powers[k] != selected[k] for k in command_fields)
                or any(selected[f"selected_{i}"] != powers[f"{radio_source}_{i}"] for i in (1, 2))):
            raise ValueError(f"Changed beam commands or pass at {key}")
        peak = float(powers["peak_power"])
        row = dict(scenario=key[0], id=key[1], pass_id=int(powers["pass_id"]), mode=mode, peak=peak)
        sources = dict(equal_frequency="equal_frequency", learned="learned",
                       fixed="radio", selected_radio=radio_source)
        for policy, source in sources.items():
            power = float(powers[f"{source}_power"])
            if not 0 < power <= peak or not np.isfinite(peak):
                raise ValueError(f"Invalid power ratio at {key}")
            loss = 10 * np.log10(peak / power)
            expected = selected[f"{'radio' if policy == 'fixed' else policy}_missed"]
            if int(loss > 3) != int(expected):
                raise ValueError(f"3 dB flag differs from frozen {policy} outcome at {key}")
            row[policy] = power
        rows.append(row)
    return rows


def report(rows):
    archived = {(int(r["scenario"]), int(r["pass_id"]), int(r["loss_db"])): r
                for r in read_rows(TRACKING / "tracker_passes.csv") if r["phase"] == "all"}
    reference = {int(r["scenario"]): r for r in read_rows(SELECTION / "summary.csv")}
    scenarios = sorted({r["scenario"] for r in rows})
    if scenarios != sorted(reference):
        raise ValueError("Recordings differ from the radio selection archive")
    recordings, passes, curves = [], [], []
    for scenario in scenarios:
        targets = [r for r in rows if r["scenario"] == scenario]
        reference_row = reference[scenario]
        mode = reference_row["mode"]
        if len(targets) != int(reference_row["sweeps"]) or any(r["mode"] != mode for r in targets):
            raise ValueError(f"Changed cohort or selection mode in Scenario {scenario}")
        peak = np.array([r["peak"] for r in targets])
        pass_ids = np.array([r["pass_id"] for r in targets])
        groups = np.unique(pass_ids)
        if len(groups) != int(reference_row["passes"]):
            raise ValueError(f"Changed pass count in Scenario {scenario}")
        for policy in POLICIES:
            losses = 10 * np.log10(peak / np.array([r[policy] for r in targets]))
            stats = summarize(losses)
            if stats["misses_3db"] != int(reference_row[policy]):
                raise ValueError(f"Changed Scenario {scenario} {policy} miss count")
            fields = dict(scenario=scenario, selected_mode=mode, policy=policy)
            recordings.append(dict(**fields, passes=len(groups), **stats))
            curves.extend(exceedance(scenario, policy, losses))
            source = {"fixed": "radio", "selected_radio": "radio" if mode == "fixed" else "tracker"}.get(policy, policy)
            for group in groups:
                pass_stats = summarize(losses[pass_ids == group])
                for threshold in THRESHOLDS:
                    expected = archived[(scenario, group, threshold)]
                    if (int(expected["sweeps"]) != pass_stats["sweeps"]
                            or int(expected[source]) != pass_stats[f"misses_{threshold}db"]):
                        raise ValueError(f"Loss and archived counts disagree for {scenario}, {group}, {policy}")
                passes.append(dict(**fields, pass_id=int(group), **pass_stats))
    return recordings, passes, curves


def guided_report(rows, path):
    measured = {(r["scenario"], r["id"]): r for r in rows}
    guided = read_rows(path)
    recordings, passes, curves = [], [], []
    encoders = ("equal_frequency", "learned")
    if {r["encoder"] for r in guided} != set(encoders):
        raise ValueError("Unexpected guided encoder labels")
    for encoder in encoders:
        actions = by_target([r for r in guided if r["encoder"] == encoder])
        if actions.keys() != measured.keys():
            raise ValueError(f"The guided {encoder} arm has different target IDs")
        for scenario in sorted({r["scenario"] for r in rows}):
            losses, pass_ids = [], []
            for key, target in measured.items():
                if key[0] != scenario:
                    continue
                action = actions[key]
                peak, first, second = (float(action[k]) for k in ("peak_power", "first_power", "second_power"))
                best = float(action["guided_power"])
                if (target["pass_id"] != int(action["pass_id"]) or peak != target["peak"]
                        or first != target[encoder] or best != max(first, second) or not 0 < second <= peak):
                    raise ValueError(f"Guided powers or pass differ from frozen data for {encoder} on {key}")
                loss = 10 * np.log10(peak / best)
                if int(loss > 3) != int(action["guided_miss"]):
                    raise ValueError(f"Guided miss differs from measured loss for {encoder} on {key}")
                losses.append(loss)
                pass_ids.append(target["pass_id"])
            losses = np.asarray(losses)
            pass_ids = np.asarray(pass_ids)
            groups = np.unique(pass_ids)
            policy = "guided_" + encoder
            recordings.append(dict(scenario=scenario, policy=policy, passes=len(groups), **summarize(losses)))
            curves.extend(exceedance(scenario, policy, losses))
            for group in groups:
                passes.append(dict(scenario=scenario, policy=policy, pass_id=int(group),
                                   **summarize(losses[pass_ids == group])))
    return recordings, passes, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--guided-sweeps", type=Path, default=STUDY / "guided_probes/results/sweeps.csv")
    args = parser.parse_args()
    rows = read_frozen_powers()
    recordings, passes, curves = report(rows)
    guided, guided_passes, guided_curves = guided_report(rows, args.guided_sweeps)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "recordings.csv", recordings)
    write_csv(args.output / "passes.csv", passes)
    write_csv(args.output / "guided_recordings.csv", guided)
    write_csv(args.output / "guided_passes.csv", guided_passes)
    write_csv(args.output / "exceedance.csv", curves + guided_curves)


if __name__ == "__main__":
    main()
