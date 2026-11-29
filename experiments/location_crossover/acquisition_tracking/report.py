"""Score the fixed commands and the causal two-probe replay on common held-out sweeps."""

import csv
import json
from pathlib import Path

import numpy as np

from ..intervals import confidence_bands
from ..run import METHODS, write_csv

STUDY = Path(__file__).resolve().parents[1]
POLICIES = (*METHODS, "radio", "tracker")
THRESHOLDS = (3, 1, 6)


def menu_counts(pass_rows, method):
    sweeps = sum(row["sweeps"] for row in pass_rows)
    radio = sum(row["radio"] for row in pass_rows)
    gps = sum(row[method] for row in pass_rows)
    menu = sum(row[method + "_menu"] for row in pass_rows)
    wrong = sum(row[method + "_wrong"] for row in pass_rows)
    potential = radio - menu
    if wrong - potential != gps - radio or wrong < 0:
        raise ValueError("Menu losses and selection errors do not reconcile to the radio gap")
    return dict(scenario=pass_rows[0]["scenario"], encoder=method, passes=len(pass_rows),
                sweeps=sweeps, radio_misses=radio, menu_misses=menu, potential_saves=potential,
                wrong_choices=wrong, gps_misses=gps, gps_minus_radio=gps - radio)


def verify_archive(scenario, rows):
    """Recover every original 3 dB miss count on each pass from array-indexed powers."""
    if scenario == 34:
        archive = STUDY / "scenario34_results/score/pass_misses.csv"
        fields = ("scored", "equal", "learned", "radio")
    else:
        archive = STUDY / "results/pass_misses.csv"
        fields = ("frames", "equal_frequency_2", "learned_2", "radio")
    with archive.open(newline="") as stream:
        original = {int(r["pass_id"]): tuple(int(r[k]) for k in fields)
                    for r in csv.DictReader(stream) if int(r.get("scenario", scenario)) == scenario}
    measured = {r["pass_id"]: (r["sweeps"], r["equal_frequency"], r["learned"], r["radio"]) for r in rows}
    if original != measured:
        raise ValueError(f"Scenario {scenario} per-pass denominators or original misses changed")


def tracker_inference(scenario, rows):
    """Two paired sweep-weighted differences, jointly resampling whole test passes."""
    sizes = np.asarray([r["sweeps"] for r in rows])
    deltas = np.asarray([[r[m] - r["tracker"] for m in METHODS] for r in rows])
    protocol = json.loads((STUDY / "protocol.json").read_text())
    estimate, lower, upper = confidence_bands(sizes, deltas, protocol, scenario)
    adjusted = dict(protocol, confidence=1 - 0.05 / 8)
    _, lower_all, upper_all = confidence_bands(sizes, deltas, adjusted, scenario)
    contrasts, deletions = [], []
    for j, method in enumerate(METHODS):
        column = deltas[:, j]
        total = int(column.sum())
        for index, row in enumerate(rows):
            remaining_sweeps = int(sizes.sum() - sizes[index])
            remaining_delta = total - int(column[index])
            deletions.append(dict(scenario=scenario, encoder=method, omitted_pass=row["pass_id"],
                                  passes=len(rows) - 1, sweeps=remaining_sweeps,
                                  gps_minus_tracker_misses=remaining_delta,
                                  gps_minus_tracker_pp=100 * remaining_delta / remaining_sweeps))
        contrasts.append(dict(scenario=scenario, encoder=method, passes=len(rows), sweeps=int(sizes.sum()),
                              gps_minus_tracker_misses=total, gps_minus_tracker_pp=100 * estimate[j],
                              simultaneous_low_pp=100 * lower[j], simultaneous_high_pp=100 * upper[j],
                              eight_recording_low_pp=100 * lower_all[j], eight_recording_high_pp=100 * upper_all[j],
                              gps_win_passes=int((column < 0).sum()), tied_passes=int((column == 0).sum()),
                              tracker_win_passes=int((column > 0).sum()),
                              equal_pass_weight_difference_pp=100 * (column / sizes).mean()))
    return contrasts, deletions


def scenario_report(cohort, trace):
    """Return seven result tables for one scenario after the tracker has run."""
    sc = cohort.scenario
    power = cohort.power
    ids = cohort.ids
    ix = np.arange(len(ids))
    peak = power.max(axis=1)
    f, s = trace["first"], trace["second"]
    first_power, second_power = power[ix, f], power[ix, s]
    startup = trace["startup"]
    if np.any(f == s) or not np.all(np.isin(np.column_stack([f, s])[startup], cohort.pair)):
        raise ValueError(f"Scenario {sc} tracker probe pair is invalid")
    selected = {m: power[ix, cohort.commands[m]] for m in METHODS}
    selected["radio"] = power[:, cohort.pair].max(axis=1)
    selected["tracker"] = np.maximum(first_power, second_power)
    if not np.array_equal(selected["tracker"], trace["selected_power"]) or not np.array_equal(
            power[ix, trace["chosen"]], selected["tracker"]):
        raise ValueError(f"Scenario {sc} tracker selected powers differ from the per-sweep commands")
    menu_power = {m: power[:, cohort.menus[m]].max(axis=1) for m in METHODS}
    for method in METHODS:
        if not np.all(np.isin(cohort.commands[method], cohort.menus[method])):
            raise ValueError(f"Scenario {sc} GPS command outside the frozen {method} menu")

    sweep_rows, pass_rows, risks = [], [], []
    for loss_db in THRESHOLDS:
        cutoff = peak * 10 ** (-loss_db / 10)
        missed = {m: selected[m] < cutoff for m in POLICIES}
        # Every later threshold uses exactly the same commands, including the tracker trace.
        if loss_db == 3:
            if not np.array_equal(trace["missed"], missed["tracker"]):
                raise ValueError(f"Scenario {sc} tracker miss mismatch")
            missed_menu = {m: menu_power[m] < cutoff for m in METHODS}
            wrong = {m: missed[m] & ~missed_menu[m] for m in METHODS}
            for i, target in enumerate(ids):
                row = dict(scenario=sc, id=int(target), pass_id=int(cohort.passes[i]),
                           grouped_utc_us="" if cohort.times_us is None else int(cohort.times_us[i]),
                           startup=int(startup[i]), reset_reason=trace["reset_reason"][i],
                           radio_1=cohort.pair[0], radio_2=cohort.pair[1], tracker_1=int(f[i]),
                           tracker_2=int(s[i]), tracker_chosen=int(trace["chosen"][i]),
                           tracker_1_power=float(first_power[i]), tracker_2_power=float(second_power[i]),
                           peak_power=float(peak[i]))
                for m in METHODS:
                    row[m + "_beam"] = int(cohort.commands[m][i])
                    row[m + "_menu_best_power"] = float(menu_power[m][i])
                    row[m + "_menu_missed"] = int(missed_menu[m][i])
                    row[m + "_wrong_choice"] = int(wrong[m][i])
                for m in POLICIES:
                    row[m + "_power"] = float(selected[m][i])
                    row[m + "_missed"] = int(missed[m][i])
                sweep_rows.append(row)
        for phase, mask in (("all", np.ones(len(ids), dtype=bool)), ("startup", startup),
                            ("continuation", ~startup)):
            phase_rows = []
            for p in np.unique(cohort.passes[mask]):
                keep = mask & (cohort.passes == p)
                row = dict(scenario=sc, loss_db=loss_db, phase=phase, pass_id=int(p), sweeps=int(keep.sum()))
                row.update({m: int(missed[m][keep].sum()) for m in POLICIES})
                for m in METHODS:
                    row[m + "_menu"] = int(missed_menu[m][keep].sum()) if loss_db == 3 else ""
                    row[m + "_wrong"] = int(wrong[m][keep].sum()) if loss_db == 3 else ""
                phase_rows.append(row)
            pass_rows.extend(phase_rows)
            risks.append(dict(scenario=sc, loss_db=loss_db, phase=phase, passes=len(phase_rows),
                              sweeps=sum(r["sweeps"] for r in phase_rows),
                              **{m: sum(r[m] for r in phase_rows) for m in POLICIES}))

    primary = [r for r in pass_rows if r["phase"] == "all" and r["loss_db"] == 3]
    verify_archive(sc, primary)
    menus = [menu_counts(primary, m) for m in METHODS]
    per_pass_menus = [dict(menu_counts([r], m), pass_id=r["pass_id"]) for r in primary for m in METHODS]
    contrasts, deletions = tracker_inference(sc, primary)
    return dict(tracker_sweeps=sweep_rows, tracker_passes=pass_rows, tracker_risks=risks,
                tracker_contrasts=contrasts, tracker_pass_deletions=deletions, menu=menus,
                menu_passes=per_pass_menus)


def write_reports(output_dir, reports):
    """Export all scenario reports as ordinary CSV files in scenario order."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = sorted(reports, key=lambda r: r["menu"][0]["scenario"])
    for name in reports[0]:
        write_csv(output_dir / (name + ".csv"), [row for report in reports for row in report[name]])
