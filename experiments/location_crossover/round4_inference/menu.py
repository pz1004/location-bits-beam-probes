"""Retrospective forward selection among the fixed-order and three menu-ranked trackers."""

import argparse
import csv
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np

from baselines.location_bits import DEFAULT_DATA, load_array, road_position
from baselines.road_segments import learn_segments

from .. import scenario34_inputs
from ..acquisition_tracking import tracker
from ..acquisition_tracking.cohorts import load_cohort
from ..acquisition_tracking.replay import TRANSFER_DATA
from ..hybrid_challenger import policy
from ..run import HERE, METHODS, fit_equal_frequency, write_csv

LOCAL = Path(__file__).resolve().parent
SCENARIOS = (2, 3, 4, 5, 6, 7, 8, 34)
MODES = ("ordered", "1", "2", "3")


def positions(train, position_data, transfer_data):
    if train.scenario != 34:
        return load_array(position_data, train.scenario, "unit2_loc")[train.ids]
    windows, _ = scenario34_inputs.gps_windows(transfer_data)
    by_id = {r["id"]: r["gps"] for r in windows}
    return np.asarray([by_id[i] for i in train.ids])


def fit(train, gps, mask):
    ids, passes, powers = train.ids[mask], train.passes[mask], train.power[mask]
    times = None if train.times_us is None else train.times_us[mask]
    tied = train.tied[mask]
    rule = tracker._training_rule(powers, ids, passes, times, tied)
    starts = tracker._reset_reasons(ids, passes, times, tied, rule["gap_threshold_us"])
    hits = powers >= powers.max(axis=1, keepdims=True) * tracker.POWER_RATIO
    x = road_position(gps[mask], np.ones(len(ids), dtype=bool))
    menus = (
        fit_equal_frequency(x, hits, 2, hits.sum(axis=0).argmax())[1],
        learn_segments(x, hits, 2)[1],
    )
    by_method = {}
    for method, mus in zip(METHODS, menus, strict=True):
        menu = sorted(set(map(int, mus)))
        if len(menu) < 2:
            raise ValueError("Cannot issue two distinct priorities in a one-beam menu")
        orders = list(permutations(menu, 2))

        def errors(order):
            retained = policy.run_trace(
                rule["startup_pair"],
                starts,
                policy.repeat_order(order, len(ids)),
                powers,
            )[2]
            return (retained < powers.max(axis=1) * tracker.POWER_RATIO).sum()

        best = min(orders, key=lambda o: (errors(o), o))
        ranks = [[b for b in beams if b in menu] for beams in rule["challengers"]]
        by_method[method] = {"menu": menu, "order": list(best), "challengers": ranks}
    return {
        "startup_pair": rule["startup_pair"],
        "gap_threshold_us": rule["gap_threshold_us"],
        "models": by_method,
    }


def rollout(rule, method, mode, reasons, powers):
    model = rule["models"][method]
    if mode == "ordered":
        commands, _, retained = policy.run_trace(
            rule["startup_pair"],
            reasons,
            policy.repeat_order(model["order"], len(reasons)),
            powers,
        )
    else:
        # A fold may assign the same beam to two segments. Truncate each
        # incumbent's cycle to its distinct available challengers.
        depth = int(mode)
        ranks = [x[:depth] for x in model["challengers"]]
        commands = np.empty((len(reasons), 2), dtype=int)
        retained = np.empty(len(reasons))
        incumbent = None
        pointer = 0
        for i, reason in enumerate(reasons):
            if reason:
                a, b = rule["startup_pair"]
                pointer = 0
            else:
                a = incumbent
                cycle = ranks[a]
                b = cycle[pointer]
                pointer = (pointer + 1) % len(cycle)
            pa, pb = powers[i, a], powers[i, b]
            winner = a if pa > pb or (pa == pb and a < b) else b
            if winner != incumbent:
                pointer = 0
            incumbent = winner
            commands[i] = a, b
            retained[i] = max(pa, pb)
    return commands, retained


def freeze(position_data, transfer_data, output):
    old = json.loads((HERE / "hybrid_challenger/results/freeze.json").read_text())[
        "scenarios"
    ]
    rules, folds = {}, []
    for sc in SCENARIOS:
        train = load_cohort(sc, "fit", position_data, transfer_data)
        gps = positions(train, position_data, transfer_data)
        totals = {m: dict.fromkeys(MODES, 0) for m in METHODS}
        for k, block in enumerate(np.array_split(np.unique(train.passes), 4)[1:], 1):
            use = train.passes < block[0]
            val = np.isin(train.passes, block)
            rule = fit(train, gps, use)
            starts = tracker._reset_reasons(
                train.ids[val],
                train.passes[val],
                None if train.times_us is None else train.times_us[val],
                train.tied[val],
                rule["gap_threshold_us"],
            )
            for method in METHODS:
                for mode in MODES:
                    _, retained = rollout(rule, method, mode, starts, train.power[val])
                    count = int(
                        (
                            retained
                            < train.power[val].max(axis=1) * tracker.POWER_RATIO
                        ).sum()
                    )
                    totals[method][mode] += count
                    folds.append(
                        {
                            "scenario": sc,
                            "encoder": method,
                            "fold": k,
                            "mode": mode,
                            "fit_passes": " ".join(
                                map(str, np.unique(train.passes[use]))
                            ),
                            "validation_passes": " ".join(map(str, block)),
                            "sweeps": int(val.sum()),
                            "misses": count,
                            "menu": " ".join(map(str, rule["models"][method]["menu"])),
                            "startup": " ".join(map(str, rule["startup_pair"])),
                        }
                    )
        rule = fit(train, gps, np.ones(len(gps), bool))
        for method in METHODS:
            m = rule["models"][method]
            ref = old[str(sc)]["models"][method]
            assert (
                m["menu"] == sorted(train.menus[method]) and m["order"] == ref["order"]
            )
            m["selection"] = min(MODES, key=totals[method].get)
            m["validation_misses"] = totals[method]
        assert rule["startup_pair"] == list(train.pair)
        rule["source_ids_sha256"] = hashlib.sha256(
            train.ids.astype("<i8").tobytes()
        ).hexdigest()
        rule["source_power_sha256"] = hashlib.sha256(
            train.power.astype("<f8").tobytes()
        ).hexdigest()
        rules[sc] = rule
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "menu_folds.csv", folds)
    frozen = output / "menu_freeze.json"
    frozen.write_text(json.dumps(rules, sort_keys=True, indent=1) + "\n")
    (output / "menu_freeze.sha256").write_text(
        hashlib.sha256(frozen.read_bytes()).hexdigest() + "  menu_freeze.json\n"
    )


def score(position_data, transfer_data, output):
    frozen = output / "menu_freeze.json"
    assert (
        hashlib.sha256(frozen.read_bytes()).hexdigest()
        == (output / "menu_freeze.sha256").read_text().split()[0]
    )
    rules = json.loads(frozen.read_text())
    with (HERE / "hybrid_challenger/results/sweeps.csv").open() as f:
        rows = {
            (int(r["scenario"]), int(r["id"]), r["encoder"]): r
            for r in csv.DictReader(f)
        }
    sweeps = []
    counts = []
    trace_checks = []
    for sc in SCENARIOS:
        test = load_cohort(sc, "test", position_data, transfer_data)
        rule = rules[str(sc)]
        reasons = policy.reset_reasons(test, rule["gap_threshold_us"])
        for method in METHODS:
            mode = rule["models"][method]["selection"]
            command, picked = rollout(rule, method, mode, reasons, test.power)
            rr = np.arange(len(picked))[:, None]
            altered = np.broadcast_to(
                test.power.max(axis=1, keepdims=True) + 1, test.power.shape
            ).copy()
            altered[rr, command] = test.power[rr, command]
            altered_command, altered_picked = rollout(
                rule, method, mode, reasons, altered
            )
            np.testing.assert_array_equal(command, altered_command)
            np.testing.assert_array_equal(picked, altered_picked)
            indices = np.flatnonzero(reasons != "")
            for a, b in zip(indices, [*indices[1:], len(test.ids)], strict=True):
                c, p = rollout(rule, method, mode, reasons[a:b], test.power[a:b])
                np.testing.assert_array_equal(c, command[a:b])
                np.testing.assert_array_equal(p, picked[a:b])
            trace_checks.append(
                {
                    "scenario": sc,
                    "encoder": method,
                    "decisions": len(test.ids),
                    "isolated_episodes": len(indices),
                    "unprobed_values_changed": 62 * len(test.ids),
                    "differing_commands": 0,
                    "differing_retained_powers": 0,
                }
            )
            peaks = test.power.max(axis=1)
            misses = (picked < peaks * tracker.POWER_RATIO).astype(int)
            old_c, old_p = rollout(rule, method, "ordered", reasons, test.power)
            for i, idx in enumerate(test.ids):
                original = rows[sc, int(idx), method]
                assert (
                    original["reset_reason"] == reasons[i]
                    and float(original["matched_power"]) == old_p[i]
                )
                assert old_c[i].tolist() == [
                    int(original["matched_1"]),
                    int(original["matched_2"]),
                ]
                sweeps.append(
                    {
                        "scenario": sc,
                        "id": int(idx),
                        "pass_id": int(test.passes[i]),
                        "encoder": method,
                        "mode": mode,
                        "first": int(command[i, 0]),
                        "second": int(command[i, 1]),
                        "retained_power": float(picked[i]),
                        "miss": int(misses[i]),
                        "old": int(original["matched_miss"]),
                        "hybrid": int(original["hybrid_miss"]),
                        "rf": int(original["selected_miss"]),
                    }
                )
            for pid in np.unique(test.passes):
                block = [
                    r
                    for r in sweeps
                    if r["scenario"] == sc
                    and r["encoder"] == method
                    and r["pass_id"] == pid
                ]
                counts.append(
                    dict(
                        scenario=sc,
                        encoder=method,
                        mode=mode,
                        pass_id=int(pid),
                        sweeps=len(block),
                        **{
                            k: sum(r[k] for r in block)
                            for k in ("old", "miss", "hybrid", "rf")
                        },
                    )
                )
    write_csv(output / "menu_sweeps.csv", sweeps)
    write_csv(output / "menu_passes.csv", counts)
    write_csv(output / "menu_trace_checks.csv", trace_checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--transfer-data", type=Path, default=TRANSFER_DATA)
    p.add_argument("--output", type=Path, default=LOCAL / "results")
    p.add_argument("--phase", choices=["all", "freeze", "score"], default="all")
    args = p.parse_args()
    if args.phase in ("all", "freeze"):
        freeze(args.position_data, args.transfer_data, args.output)
    if args.phase in ("all", "score"):
        score(args.position_data, args.transfer_data, args.output)


if __name__ == "__main__":
    main()
