"""Replay two retrospective checks on the original held-out sweeps with frozen policies."""

import argparse
import json
from pathlib import Path

import numpy as np

from baselines.location_bits import DEFAULT_DATA

from ..acquisition_tracking.cohorts import load_cohort
from ..acquisition_tracking.replay import TRANSFER_DATA
from ..acquisition_tracking.tracker import POWER_RATIO
from ..hybrid_challenger.policy import reset_reasons
from ..round4_inference.menu import SCENARIOS, rollout
from ..run import HERE, METHODS
from ..snr_endpoint.replay import order_rows
from ..verify_archive import read_rows
from .replay import BASE, equal, verify_manifest


def pass_signs(savings):
    return {
        "wins": int(np.sum(savings > 0)),
        "ties": int(np.sum(savings == 0)),
        "losses": int(np.sum(savings < 0)),
    }


def trackers(position, native):
    source = HERE / "round4_inference/results"
    rules = json.loads((source / "menu_freeze.json").read_text())
    archived = read_rows(source / "menu_sweeps.csv")
    records = []
    for sc in SCENARIOS:
        cohort = load_cohort(sc, "test", position, native)
        rule = rules[str(sc)]
        starts = reset_reasons(cohort, rule["gap_threshold_us"])
        threshold = cohort.power.max(axis=1) * POWER_RATIO
        for encoder in METHODS:
            rows = [
                r
                for r in archived
                if int(r["scenario"]) == sc and r["encoder"] == encoder
            ]
            equal(len(rows), len(cohort.ids), "tracker cohort size")
            reference = order_rows(rows, cohort, ["first", "second", "miss", "hybrid"])
            mode = rule["models"][encoder]["selection"]
            commands, retained = rollout(rule, encoder, mode, starts, cohort.power)
            np.testing.assert_array_equal(commands, reference[:, :2])
            np.testing.assert_array_equal(retained < threshold, reference[:, 2])
            _, retained_three = rollout(rule, encoder, "3", starts, cohort.power)
            selected, guided = reference[:, 2], reference[:, 3]
            depth_three = (retained_three < threshold).astype(int)
            signs = np.array(
                [
                    (selected - guided)[cohort.passes == p].sum()
                    for p in np.unique(cohort.passes)
                ]
            )
            records.append(
                {
                    "scenario": sc,
                    "encoder": encoder,
                    "selected_mode": mode,
                    "sweeps": len(threshold),
                    "selected_misses": int(selected.sum()),
                    "depth3_misses": int(depth_three.sum()),
                    "guided_misses": int(guided.sum()),
                    "selected_minus_guided": int((selected - guided).sum()),
                    "depth3_minus_guided": int((depth_three - guided).sum()),
                    "selected_minus_guided_pass_signs": pass_signs(signs),
                }
            )
    summary = {}
    for encoder in METHODS:
        subset = [r for r in records if r["encoder"] == encoder]
        pooled = {}
        for control in ("selected", "depth3"):
            rates = [
                (r[f"{control}_misses"] - r["guided_misses"]) / r["sweeps"]
                for r in subset
            ]
            pooled[f"{control}_minus_guided_pp"] = round(100 * float(np.mean(rates)), 9)
        pooled["selected_minus_guided_pass_signs"] = {
            sign: sum(r["selected_minus_guided_pass_signs"][sign] for r in subset)
            for sign in ("wins", "ties", "losses")
        }
        summary[encoder] = pooled
    return {"per_recording": records, "equal_recording_weight": summary}


def scenario34(position, native):
    cohort = load_cohort(34, "test", position, native)
    peak = cohort.power.max(axis=1)
    geographic = [
        r
        for r in read_rows(HERE / "payload_floor/results/actions.csv")
        if r["scenario"] == "34"
    ]
    neural = read_rows(HERE / "scenario34_class_menu/results/actions.csv")
    radio = [
        r
        for r in read_rows(HERE / "radio_selection/results/score/sweeps.csv")
        if r["scenario"] == "34"
    ]
    observed = read_rows(HERE / "scenario34_class_menu/results/sweeps.csv")
    equal(len(observed), len(cohort.ids), "scored neural cohort size")
    reference = order_rows(observed, cohort, ["bits_2", "bits_3", "selected"])
    misses = {}
    for encoder, rows, prefix in (
        ("geographic", geographic, "menu_index"),
        ("neural", neural, "bits"),
    ):
        commands = order_rows(rows, cohort, [f"{prefix}_2", f"{prefix}_3"])
        failed = (
            np.take_along_axis(cohort.power, commands, axis=1)
            < peak[:, None] * POWER_RATIO
        )
        for i, bits in enumerate((2, 3)):
            misses[f"{encoder}_{bits}"] = failed[:, i]
            if encoder == "neural":
                np.testing.assert_array_equal(failed[:, i], reference[:, i])
    pair = order_rows(radio, cohort, ["selected_1", "selected_2"])
    misses["selected_rf"] = (
        np.take_along_axis(cohort.power, pair, axis=1).max(axis=1) < peak * POWER_RATIO
    )
    np.testing.assert_array_equal(misses["selected_rf"], reference[:, 2])
    (floor,) = (
        float(r["floor_mean"])
        for r in read_rows(HERE / "snr_endpoint/results/floors.csv")
        if r["scenario"] == "34"
    )
    gated = 10 * np.log10(peak / floor) >= 6

    def counts(keep):
        return {
            "sweeps": int(keep.sum()),
            "passes": len(np.unique(cohort.passes[keep])),
            **{name: int(values[keep].sum()) for name, values in misses.items()},
        }

    return {
        "all": counts(np.ones(len(peak), dtype=bool)),
        "ge6": counts(gated),
        "ge6_by_pass": {
            str(p): counts(gated & (cohort.passes == p))
            for p in np.unique(cohort.passes)
        },
        "ge6_excluding_pass_29": counts(gated & (cohort.passes != 29)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--native-data", type=Path, default=TRANSFER_DATA)
    p.add_argument("--output", type=Path, help="Write regenerated JSON to a new file.")
    args = p.parse_args()
    verify_manifest()
    result = {
        "tracker": trackers(args.position_data, args.native_data),
        "scenario34_payload": scenario34(args.position_data, args.native_data),
    }
    if args.output:
        with args.output.open("x") as f:
            f.write(json.dumps(result, indent=2) + "\n")
    else:
        equal(
            result,
            json.loads((BASE / "reviewer_checks.json").read_text()),
            "reviewer checks",
        )
        print(
            "Verified common-depth tracker savings, pass signs and Scenario 34 encoder comparisons."
        )


if __name__ == "__main__":
    main()
