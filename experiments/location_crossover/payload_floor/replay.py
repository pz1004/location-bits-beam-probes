"""Replay retrospective payload floors and fitted road-, cell- and menu-index encoders."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from baselines.location_bits import DEFAULT_DATA, load_array, road_position
from .. import scenario34_inputs
from ..acquisition_tracking.cohorts import load_cohort
from ..acquisition_tracking.tracker import POWER_RATIO
from ..run import HERE, fit_equal_frequency, write_csv
from ..scenario34_payload import cells, segments
from ..transfer_32_33.clock_check import DEFAULT_DATA as NATIVE
from ..verify_archive import read_rows
from . import menu
from .oracle import exact_cover
from . import summary
from .contrasts import contrasts


def coordinates(scenario, position_data, native, fit, test):
    if scenario == 34:
        windows, _ = scenario34_inputs.gps_windows(native)
        lookup = {r["id"]: r["gps"] for r in windows}
        return tuple(np.array([lookup[i] for i in c.ids]) for c in (fit, test))
    gps = load_array(position_data, scenario, "unit2_loc")
    return gps[fit.ids], gps[test.ids]


def original_commands(scenario):
    if scenario == 34:
        return {int(r["id"]): r for r in read_rows(HERE/"scenario34_payload/results/actions.csv")}
    return {int(r["id"]): r for r in read_rows(HERE/"budget_radio/results/sweeps.csv")
            if int(r["scenario"]) == scenario}


def run_scenario(s, position, native):
    fit, test = (load_cohort(s, side, position, native) for side in ("fit", "test"))
    fgps, tgps = coordinates(s, position, native, fit, test)
    stacked = np.vstack((fgps, tgps))
    road = road_position(stacked, np.arange(len(stacked)) < len(fgps))
    train_x, test_x = np.split(road, [len(fgps)])
    covered = fit.power >= fit.power.max(axis=1, keepdims=True) * POWER_RATIO
    learned = segments.learned_maps(train_x, covered)
    fine, folds = menu.fit_menu(fgps, covered, fit.passes)
    actions, models = {}, {}
    global_beam = int(covered.sum(axis=0).argmax())
    for b in range(7):
        qr = fit_equal_frequency(train_x, covered, b, global_beam)
        for label, (cuts, beams) in (("quantile", qr), ("optimized", learned[b])):
            name = f"{label}_{b}"
            actions[name] = beams[np.searchsorted(cuts, test_x, side="right")]
            models[name] = dict(cuts=cuts.tolist(), beams=beams.tolist())
        model = cells.fit_cells(fgps, covered, b)
        actions[f"cells_{b}"] = cells.decode_cells(tgps, model)
        models[f"cells_{b}"] = model
        tree, assignment = fine[b]
        models[f"menu_index_{b}"] = dict(partition=tree, **assignment)
        actions[f"menu_index_{b}"] = np.array(assignment["cell_beams"])[menu.assign(tgps, tree)]

    original = original_commands(s)
    for b in range(7 if s == 34 else 5):
        suffix = "" if s == 34 else "_beam"
        for source, old in (("quantile", "equal_frequency"), ("optimized", "learned"), ("cells", "cells")):
            if source == "cells" and s != 34:
                continue
            np.testing.assert_array_equal(actions[f"{source}_{b}"],
                                          [int(original[i][f"{old}_{b}{suffix}"]) for i in test.ids])
    hits = test.power >= test.power.max(axis=1, keepdims=True) * POWER_RATIO
    witness = exact_cover(hits)
    oracle = {r["q"]: r["floor"] for r in witness}
    archive_pair = next(r for r in read_rows(HERE/"all_pairs_review.csv") if int(r["scenario"]) == s)
    if int(archive_pair["min_pair_misses"]) != oracle[2]:
        raise ValueError("Best pair differs from original complete enumeration")
    radio = [r for r in read_rows(HERE/"radio_selection/results/score/sweeps.csv") if int(r["scenario"]) == s]
    if [(int(r["id"]), int(r["pass_id"])) for r in radio] != list(zip(test.ids, test.passes)):
        raise ValueError("Mismatch between RF comparator and GPS cohort")
    for nm, prefix, missed in (("fixed", "radio", "radio_missed"),
                                ("selected", "selected", "selected_radio_missed")):
        pairs = np.array([[int(r[f"{prefix}_1"]), int(r[f"{prefix}_2"])] for r in radio])
        check = ~hits[np.arange(len(hits))[:, None], pairs].any(axis=1)
        np.testing.assert_array_equal(check, [int(r[missed]) for r in radio])
    fixed = np.array([int(r["radio_missed"]) for r in radio])
    selected = np.array([int(r["selected_radio_missed"]) for r in radio])
    outcomes = dict(fixed=fixed, selected=selected)
    totals, decomps = [], []
    for nm, commands in actions.items():
        name, b = nm.rsplit("_", 1)
        failures = ~hits[np.arange(len(hits)), commands]
        outcomes[nm] = failures
        model = models[nm]
        menu_beams = model["menu"] if name == "menu_index" else model["beams"]
        missed_by_menu = int((~hits[:, menu_beams].any(axis=1)).sum())
        total = int(failures.sum())
        E = oracle[2**int(b)]
        if not E <= missed_by_menu <= total:
            raise ValueError("Unreconciled menu coverage decomposition")
        totals.append(dict(scenario=s, encoder=name, bits=b, n=len(hits), passes=len(set(test.passes)),
                           misses=total, oracle=E, fixed=int(fixed.sum()), selected=int(selected.sum()),
                           cells=len(model["partition"]["leaves"]) if name=="menu_index" else ""))
        if b == "2":
            decomps.append(dict(scenario=s, encoder=name, n=len(hits), oracle=E,
                                menu_shortfall=missed_by_menu-E, wrong_choices=total-missed_by_menu, misses=total))
    sweeps = [dict(scenario=s, id=int(idx), pass_id=int(pid), **{k:int(v[j]) for k,v in actions.items()})
              for j,(idx,pid) in enumerate(zip(test.ids,test.passes,strict=True))]
    passes = []
    for pid in np.unique(test.passes):
        take = test.passes == pid
        passes.append(dict(scenario=s, pass_id=int(pid), n=int(take.sum()),
                           **{k:int(v[take].sum()) for k,v in outcomes.items()}))
    for r in [*witness, *folds]:
        r["scenario"] = s
    return dict(floors=witness, folds=folds, results=totals, decomposition=decomps, actions=sweeps, passes=passes),models


def run(position, native, output):
    if output.exists():
        raise FileExistsError(f"Choose a new results directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        build = Path(tmp)/"archive"
        build.mkdir()
        all_rows, models = {}, {}
        for s in (2,3,4,5,6,7,8,34):
            print(f"Scenario {s}", flush=True)
            rows, fitted = run_scenario(s, position, native)
            models[str(s)] = fitted
            for k, v in rows.items():
                all_rows.setdefault(k, []).extend(v)
        for k, rows in all_rows.items():
            write_csv(build/f"{k}.csv", rows)
        (build/"maps.json").write_text(json.dumps(models,sort_keys=True,separators=(",",":"))+"\n")
        gated = summary.calculate(position, native, build)
        write_csv(build/"gates.csv", gated)
        write_csv(build/"pooled.csv", summary.summarize(gated))
        write_csv(build/"scenario34_contrasts.csv", contrasts(build/"passes.csv"))
        manifest = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(build.iterdir())}
        (build/"digests.json").write_text(json.dumps(manifest,indent=2)+"\n")
        build.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position-data",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--native-data",type=Path,default=NATIVE)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    run(args.position_data,args.native_data,args.output)
