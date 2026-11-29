"""Scenario 2 recorded-row sensitivity of the frozen two-bit, one-probe encoders."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from baselines.location_bits import DEFAULT_DATA, load_array
from ..all_pairs_review import read_rows
from ..followup_diagnostics.scenario2_clock import rows_and_checks
from ..intervals import confidence_bands
from ..native_split_sensitivity.replay import DEFAULT_NATIVE
from ..run import HERE, METHODS, write_csv
from ..session_feasibility.inventory import metre_scale

LAGS = range(6)


def common_targets(records):
    # Only whole seconds are independently supported by camera filenames.
    ids, gaps = [], []
    run = 0
    last = None
    for r in records:
        if not r["held_out"] or r["fix_type"] != "3D":
            run, last = 0, None
            continue
        if last is None or last["native_sequence"] != r["native_sequence"]:
            run = 0
        else:
            second_step = r["capture_ms_since_midnight"] // 1000 - last["capture_ms_since_midnight"] // 1000
            if r["native_index"] != last["native_index"] + 1 or second_step not in (0, 1):
                gaps.append(r["native_index"])
                run = 0
        run += 1
        if run > max(LAGS):
            ids.append(r["gathered_row"])
        last = r
    return np.array(ids), gaps


def apply_lags(records, ids, archived, gps, power):
    # These stateless frozen maps assign the same beam on an earlier row wherever that fix is used.
    # Previous rows provide the archived GPS-only commands. All outcomes use the target row's RF.
    scale = metre_scale(float(gps[ids, 0].mean()))
    rows = []
    for lag in LAGS:
        prev = ids - lag
        displacement = np.linalg.norm((gps[ids] - gps[prev]) * scale, axis=1)
        for j, (i, h) in enumerate(zip(ids, prev, strict=True)):
            original, earlier = archived[i], archived[h]
            r = dict(id=int(i), gps_source_row=int(h), lag_rows=lag,
                     native_sequence=records[i]["native_sequence"], released_pass=records[i]["gathered_pass"],
                     horizontal_displacement_m=displacement[j], fixed_miss=int(original["fixed"]),
                     selected_radio_miss=int(original["selected_radio"]))
            cutoff = power[i].max() * 10 ** (-3 / 10)
            for method in METHODS:
                name = f"{method}_2"
                beam = int(earlier[name + "_beam"])
                new = int(power[i, beam] < cutoff)
                before = int(original[name])
                if lag == 0 and new != before:
                    raise ValueError(f"Lag zero did not reproduce {method} at target {i}")
                r.update({method + "_beam": beam, method + "_changed": int(beam != int(original[name + "_beam"])),
                          method + "_miss": new, method + "_repair": int(before and not new),
                          method + "_new_miss": int(new and not before)})
            rows.append(r)
    return rows


def summarize(rows, lag, sequence=None):
    selected = [r for r in rows if r["lag_rows"] == lag and (sequence is None or r["native_sequence"] == sequence)]
    shifts = [r["horizontal_displacement_m"] for r in selected]
    q1, median, q3 = np.percentile(shifts, [25, 50, 75])
    result = dict(lag_rows=lag, native_sequences=len({r["native_sequence"] for r in selected}),
                  sweeps=len(selected), displacement_q25_m=q1, displacement_median_m=median, displacement_q75_m=q3)
    if sequence is not None:
        result["native_sequence"] = sequence
    keys = ["fixed_miss", "selected_radio_miss", *(m + "_" + k for m in METHODS
                                                   for k in ("miss", "changed", "repair", "new_miss"))]
    result.update({k: sum(r[k] for r in selected) for k in keys})
    return result


def run(data, native, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output: {output}")
    with ZipFile(native) as handle:
        records, clock = rows_and_checks(handle, data)
    ids, gaps = common_targets(records)
    gps = load_array(data, 2, "unit2_loc")
    powers = load_array(data, 2, "unit1_pwr_60ghz")
    old = {int(r["id"]): r for r in read_rows(HERE / "budget_radio/results/sweeps.csv") if int(r["scenario"]) == 2}
    if set(old) != {r["gathered_row"] for r in records if r["held_out"]}:
        raise ValueError("Held-out target IDs have changed")
    rows = apply_lags(records, ids, old, gps, powers)
    sequences = sorted({r["native_sequence"] for r in rows})
    passes = [summarize(rows, lag, p) for p in sequences for lag in LAGS]
    summary = [summarize(rows, lag) for lag in LAGS]
    # The ten nonzero contrasts against lag zero share their draws and one family.
    sizes = [r["sweeps"] for r in passes if r["lag_rows"] == 0]
    deltas = [[r[m + "_new_miss"] - r[m + "_repair"] for r in passes
               if r["native_sequence"] == p and r["lag_rows"] > 0 for m in METHODS] for p in sequences]
    protocol = json.loads((HERE / "protocol.json").read_text())
    est, lo, hi = confidence_bands(sizes, deltas, protocol, 2)
    contrasts = []
    for k, (lag, method) in enumerate((lag, method) for lag in LAGS if lag > 0 for method in METHODS):
        expected = summary[lag][method + "_miss"] - summary[0][method + "_miss"]
        if expected != np.sum(deltas, axis=0)[k]:
            raise ValueError("Lag difference and repairs disagree")
        contrasts.append(dict(lag_rows=lag, encoder=method, lag_minus_zero_misses=expected,
                              difference_pp=100 * est[k], simultaneous_low_pp=100 * lo[k],
                              simultaneous_high_pp=100 * hi[k]))
    audit = dict(native_manifest_sha256=clock["manifest_sha256"], held_out_targets=len(old), common_targets=len(ids),
                 held_out_3d_fixes=sum(r["held_out"] and r["fix_type"] == "3D" for r in records),
                 native_sequences=sequences, interrupted_sequences_restart_native_ids=gaps,
                 original_target_mean_latitude_deg=float(gps[ids, 0].mean()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "results"
        stage.mkdir()
        for name, values in (("sweeps", rows), ("passes", passes), ("summary", summary), ("contrasts", contrasts)):
            write_csv(stage / f"{name}.csv", values)
        (stage / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--native-zip", type=Path, default=DEFAULT_NATIVE)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    run(args.position_data, args.native_zip, args.output)
