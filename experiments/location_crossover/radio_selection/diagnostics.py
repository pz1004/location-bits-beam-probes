"""Reconcile fixed-pair/menu outcomes by sweep and assess Scenario 2's frozen commands."""

import json
from pathlib import Path

import numpy as np

from ..pass_conditional_intervals import conditional_bands
from ..run import METHODS, write_csv


def scenario2_sensitivity(cohort, misses, radio_miss, startup):
    """Use the original per-tail bound for the four tails of two GPS-minus-pair contrasts."""
    pass_starts = np.r_[True, cohort.passes[1:] != cohort.passes[:-1]]
    if not np.array_equal(startup, pass_starts):
        raise ValueError("Scenario 2 archived starts differ from its pass entries")
    pass_ids = np.unique(cohort.passes)
    result = {
        "scenario": 2,
        "analysis": "Retrospective two-bit fixed-command sensitivity",
        "estimand": "Expected sweep-weighted miss differences at the observed targets, pass sizes and commands",
        "assumption": "RF outcomes independent across passes, with arbitrary within-pass dependence",
        "interval": "Two-sided simultaneous 95% conditional Hoeffding bounds, four tails at 0.05/4 each",
        "sweeps": len(startup), "passes": len(pass_ids), "startup_sweeps": int(startup.sum()),
        "continuing_sweeps": int((~startup).sum()), "fixed_pair_misses": int(radio_miss.sum()),
        "fixed_pair_startup_misses": int(radio_miss[startup].sum()),
        "fixed_pair_continuing_misses": int(radio_miss[~startup].sum()), "encoders": {},
    }
    for method, other in (("equal_frequency", "learned"), ("learned", "equal_frequency")):
        # The archived function names its focal encoder "learned". Use each encoder in
        # turn and retain only its fixed-pair bounds; this reports exactly four tails.
        actions = [dict(pass_id=int(p), learned=int(f), equal=int(o),
                        radio_1=cohort.pair[0], radio_2=cohort.pair[1])
                   for p, f, o in zip(cohort.passes, cohort.commands[method],
                                       cohort.commands[other], strict=True)]
        failures = np.column_stack([misses[method], misses[other], radio_miss])
        interval = conditional_bands(actions, failures)["learned_minus_radio"]
        deltas = misses[method].astype(int) - radio_miss.astype(int)
        pass_deltas = {int(p): int(deltas[cohort.passes == p].sum()) for p in pass_ids}
        result["encoders"][method] = dict(
            interval_pp=interval, misses=int(misses[method].sum()),
            startup_misses=int(misses[method][startup].sum()),
            continuing_misses=int(misses[method][~startup].sum()),
            net_saves=int(-deltas.sum()), continuing_net_saves=int(-deltas[~startup].sum()),
            passes_with_fewer_misses=sum(d < 0 for d in pass_deltas.values()),
            encoder_minus_fixed_misses_by_pass=pass_deltas)
    return result


def paired_counts(scenario, method, gps_miss, menu_miss, radio_miss):
    if np.any(menu_miss & ~gps_miss):
        raise ValueError("A commanded beam succeeded outside the verified menu coverage")
    wrong = gps_miss & ~menu_miss
    gain = int((radio_miss & ~menu_miss).sum())
    loss = int((menu_miss & ~radio_miss).sum())
    forgone = int((wrong & radio_miss).sum())
    introduced = int((wrong & ~radio_miss).sum())
    gps_wins = int((~gps_miss & radio_miss).sum())
    radio_wins = int((gps_miss & ~radio_miss).sum())
    if (gps_wins != gain - forgone or radio_wins != loss + introduced
            or radio_wins - gps_wins != int(gps_miss.sum()) - int(radio_miss.sum())):
        raise ValueError("Paired outcomes do not reconcile to the total miss difference")
    return dict(scenario=scenario, encoder=method, sweeps=len(radio_miss),
                fixed_pair_misses=int(radio_miss.sum()), menu_misses=int(menu_miss.sum()),
                menu_covers_pair_miss=gain, pair_covers_menu_miss=loss, net_menu_advantage=gain - loss,
                wrong_choices=int(wrong.sum()), missed_possible_repairs=forgone,
                wrong_choices_on_pair_success=introduced, gps_wins=gps_wins, fixed_pair_wins=radio_wins,
                both_miss=int((gps_miss & radio_miss).sum()), both_succeed=int((~gps_miss & ~radio_miss).sum()),
                gps_misses=int(gps_miss.sum()), gps_minus_fixed_misses=radio_wins - gps_wins)


def evaluate(cohort, archived_rows):
    """Check all archived decisions/outcomes against 64-beam powers on identical (scenario, id) keys."""
    archived = {int(r["id"]): r for r in archived_rows}
    if (len(archived) != len(archived_rows) or len(np.unique(cohort.ids)) != len(cohort.ids)
            or set(archived) != set(cohort.ids)):
        raise ValueError(f"Missing or duplicate held-out IDs in Scenario {cohort.scenario}")
    rows = [archived[i] for i in cohort.ids]

    def check_field(name, values):
        actual = np.array([int(r[name]) for r in rows])
        if not np.all(actual == values):
            raise ValueError(f"Scenario {cohort.scenario} original {name} differs at matching IDs")

    check_field("scenario", cohort.scenario)
    check_field("pass_id", cohort.passes)
    check_field("radio_1", cohort.pair[0])
    check_field("radio_2", cohort.pair[1])
    peaks = cohort.power.max(axis=1, keepdims=True)
    coverage = cohort.power >= peaks * 10 ** (-3 / 10)
    counts_3db = coverage.sum(axis=1)
    counts_6db = (cohort.power >= peaks * 10 ** (-6 / 10)).sum(axis=1)
    radio_miss = ~coverage[:, cohort.pair].any(axis=1)
    check_field("radio_missed", radio_miss)
    summary, misses = [], {}
    paired = [dict(scenario=cohort.scenario, id=int(i), pass_id=int(p), acceptable_beams_3db=int(n3),
                   acceptable_beams_6db=int(n6), fixed_pair_missed=int(r))
              for i, p, n3, n6, r in zip(cohort.ids, cohort.passes, counts_3db, counts_6db, radio_miss, strict=True)]
    for method in METHODS:
        commands = cohort.commands[method]
        if not np.all(np.isin(commands, cohort.menus[method])):
            raise ValueError(f"Scenario {cohort.scenario} {method} command outside its menu")
        gps_miss = ~coverage[np.arange(len(commands)), commands]
        menu_miss = ~coverage[:, cohort.menus[method]].any(axis=1)
        check_field(method + "_beam", commands)
        check_field(method + "_missed", gps_miss)
        check_field(method + "_menu_missed", menu_miss)
        check_field(method + "_wrong_choice", gps_miss & ~menu_miss)
        summary.append(paired_counts(cohort.scenario, method, gps_miss, menu_miss, radio_miss))
        misses[method] = gps_miss
        for row, beam, miss, menu in zip(paired, commands, gps_miss, menu_miss, strict=True):
            row[method + "_beam"] = int(beam)
            row[method + "_missed"] = int(miss)
            row[method + "_menu_missed"] = int(menu)
    endpoints = []
    for loss_db, counts in ((3, counts_3db), (6, counts_6db)):
        lower, median, upper = np.percentile(counts, [25, 50, 75])
        endpoints.append(dict(scenario=cohort.scenario, sweeps=len(counts), beams=coverage.shape[1], loss_db=loss_db,
                              median_acceptable_beams=median, q25=lower, q75=upper,
                              sweeps_all_beams_acceptable=int((counts == coverage.shape[1]).sum())))
    report = dict(paired_outcomes=paired, paired_summary=summary, endpoint_summary=endpoints)
    if cohort.scenario == 2:
        startup = np.array([bool(int(row["startup"])) for row in rows])
        report["scenario2_sensitivity"] = scenario2_sensitivity(cohort, misses, radio_miss, startup)
    return report


def write_reports(score_dir, reports):
    reports = sorted(reports, key=lambda r: r["endpoint_summary"][0]["scenario"])
    for name in ("paired_outcomes", "paired_summary", "endpoint_summary"):
        write_csv(Path(score_dir) / (name + ".csv"), [row for report in reports for row in report[name]])
    sensitivity, = [report["scenario2_sensitivity"] for report in reports if "scenario2_sensitivity" in report]
    (Path(score_dir) / "scenario2_sensitivity.json").write_text(json.dumps(sensitivity, indent=2) + "\n")
