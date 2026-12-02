"""Recorded-row lags 0–5 on common within-pass targets in the position-release Scenarios 3–8."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baselines.location_bits import DEFAULT_DATA, load_array
from ..acquisition_tracking.cohorts import load_cohort
from ..all_pairs_review import read_rows
from ..intervals import confidence_bands
from ..run import HERE, METHODS, write_csv
from ..session_feasibility.inventory import metre_scale
from ..transfer_32_33.replay import digest, store_json

LAGS = tuple(range(6))
PROTOCOL = json.loads((HERE / "protocol.json").read_text())


def analyze(data, scenario, archived):
    cohort = load_cohort(scenario, "test", data, None)
    ids, passes = cohort.ids, cohort.passes
    gps = load_array(data, scenario, "unit2_loc")
    if np.any(np.diff(ids) != 1) or np.any(np.diff(passes) < 0) or not np.isfinite(gps).all():
        raise ValueError("Expected consecutive held-out release rows in group order and finite GPS")
    if ids.tolist() != [int(r["id"]) for r in archived] or passes.tolist() != [int(r["pass_id"]) for r in archived]:
        raise ValueError("Original held-out sweep identifiers or pass groups differ")
    cutoff = cohort.power.max(axis=1) * 10 ** (-3 / 10)
    fixed = cohort.power[:, cohort.pair].max(axis=1) < cutoff
    if not np.array_equal(fixed, [int(r["fixed"]) for r in archived]):
        raise ValueError("Fixed radio differs from the archived sweep outcomes")
    for method in METHODS:
        beams = cohort.commands[method]
        misses = cohort.power[np.arange(len(ids)), beams] < cutoff
        if (not np.array_equal(beams, [int(r[method + "_2_beam"]) for r in archived])
                or not np.array_equal(misses, [int(r[method + "_2"]) for r in archived])):
            raise ValueError("Frozen decisions or lag-zero outcomes differ from the original replay")

    # Monotone release-group order and consecutive row indices have been verified above.
    max_lag = max(LAGS)
    keep = np.flatnonzero(passes[max_lag:] == passes[:-max_lag]) + max_lag
    selected_passes = passes[keep]
    groups = np.unique(selected_passes)
    scale = metre_scale(float(gps[ids[keep], 0].mean()))
    rows = [dict(scenario=scenario, id=int(ids[i]), pass_id=int(passes[i]), fixed=int(fixed[i])) for i in keep]
    summaries, blocks = [], []
    for lag in LAGS:
        distances = np.linalg.norm((gps[ids[keep]] - gps[ids[keep - lag]]) * scale, axis=1)
        for method in METHODS:
            source_beams = cohort.commands[method][keep - lag]
            base_beams = cohort.commands[method][keep]
            before = cohort.power[keep, base_beams] < cutoff[keep]
            after = cohort.power[keep, source_beams] < cutoff[keep]
            flags = {"fixed": fixed[keep], "lag_zero": before, "lagged": after, "changed": source_beams != base_beams,
                     "repairs": before & ~after, "new_misses": ~before & after}
            if np.any((after != before) & ~flags["changed"]):
                raise ValueError("Miss status changed without a command change")
            key = dict(scenario=scenario, encoder=method, lag_rows=lag)
            for j, row in enumerate(rows):
                row[f"{method}_{lag}_beam"] = int(source_beams[j])
                row[f"{method}_{lag}_miss"] = int(after[j])
            for pid in groups:
                group = selected_passes == pid
                blocks.append(dict(**key, pass_id=int(pid), n=int(group.sum()),
                                   **{k: int(v[group].sum()) for k, v in flags.items()}))
            summaries.append(dict(**key, original_n=len(ids), common_n=len(keep), passes=len(groups),
                                  displacement_median_m=float(np.median(distances)),
                                  **{k: int(v.sum()) for k, v in flags.items()}))
    contrasts = [r for r in summaries if r["lag_rows"] > 0]
    block_index = {(r["pass_id"], r["lag_rows"], r["encoder"]): r for r in blocks}
    counts = [[block_index[p, r["lag_rows"], r["encoder"]] for r in contrasts] for p in groups]
    sizes = [group[0]["n"] for group in counts]
    deltas = np.array([[r["new_misses"] - r["repairs"] for r in group] for group in counts])
    estimates, lo, hi = 100 * np.array(confidence_bands(sizes, deltas, PROTOCOL, scenario))
    for r, estimate, lower, upper in zip(contrasts, estimates, lo, hi, strict=True):
        if r["lagged"] - r["lag_zero"] != r["new_misses"] - r["repairs"]:
            raise ValueError("Repair and miss accounting differs")
        r.update(lag_minus_zero_pp=estimate, simultaneous_low_pp=lower, simultaneous_high_pp=upper)
    for r in summaries:
        if r["lag_rows"] == 0:
            r.update(lag_minus_zero_pp=0., simultaneous_low_pp=0., simultaneous_high_pp=0.)
    return rows, blocks, summaries


def run(data, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    outcomes = HERE / "budget_radio/results/sweeps.csv"
    archived = read_rows(outcomes)
    sweep_rows, pass_rows, summary = [], [], []
    for scenario in range(3, 9):
        rows, blocks, totals = analyze(data, scenario, [r for r in archived if int(r["scenario"]) == scenario])
        sweep_rows.extend(rows)
        pass_rows.extend(blocks)
        summary.extend(totals)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        for file, rows in (("sweeps", sweep_rows), ("passes", pass_rows), ("summary", summary)):
            write_csv(stage / (file + ".csv"), rows)
        store_json(stage / "audit.json", {
            "status": "Retrospective sensitivity to recorded row order only. No new model fit.",
            "lags_rows": list(LAGS), "common_targets": "Held-out target and previous five consecutive release indices "
              "within the same released group. Only raw unit2_loc is used. No clock or fix-quality fields accompany "
              "these arrays; unreleased acquisitions, native pass boundaries and elapsed time cannot be reconstructed.",
            "ci": "Original shared whole-pass bootstrap. Ten lag-minus-zero contrasts (two encoders, five nonzero "
              "lags) jointly within each recording. No across-recording adjustment. Full range below eight groups.",
            "policy_sha256": digest(HERE / "results/policies.json"), "archive_sweep_sha256": digest(outcomes),
            "source_rows": "Zero-based. The GPS source for lag L and target i is release row i-L.",
        })
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.position_data, a.output)
