"""Paired sensitivity to two recorded earlier GPS fixes with the Scenario 34 maps frozen."""

import json
from pathlib import Path

import numpy as np

from .. import scenario34_inputs
from ..intervals import confidence_bands
from ..run import HERE, METHODS, write_csv
from ..scenario34_freeze import DEFAULT_OUTPUT, verify_commitment
from ..scenario34_gap import FREEZE_SHA
from ..transfer_32_33 import clock_check, replay
from ..session_feasibility.inventory import metre_scale


def _paired_fixes(data, ids):
    """Join earlier fixes by the original challenge paths, before inspecting their RF."""
    base = scenario34_inputs.directory(data)
    fields = ["index", "seq_index", "time_stamp", "unit1_radar", "unit2_loc",
              "unit2_interpolated_position", "unit2_mode_fix_type"]
    native = {Path(r["unit1_radar"]): r for r in
              clock_check.projected_records(base / "scenario34_dev.csv", fields)}
    fields = ["unit1_radar_1", "unit1_radar_2", "unit1_radar_5", "unit2_loc_1", "unit2_loc_2"]
    found, retained, cache = set(), {}, {}
    for sample in clock_check.projected_records(data / clock_check.CHALLENGE_NAME, fields):
        prefix = Path("scenario34")
        target_path = Path(sample["unit1_radar_5"])
        if not target_path.is_relative_to(prefix):
            continue
        target = native[target_path.relative_to(prefix)]
        idx = int(target["index"])
        if idx not in ids:
            continue
        if idx in found:
            raise ValueError("Duplicate challenge target")
        found.add(idx)
        options = {}
        for slot, lag, step in ((1, "t4", 8), (2, "t3", 6)):
            early = native[Path(sample[f"unit1_radar_{slot}"]).relative_to(prefix)]
            fix_id = int(early["index"])
            if (idx - fix_id != step or target["seq_index"] != early["seq_index"]
                    or Path(sample[f"unit2_loc_{slot}"]) != prefix / early["unit2_loc"]):
                raise ValueError(f"Inconsistent GPS join for target {idx}")
            if fix_id not in cache:
                cache[fix_id] = clock_check.prior_fix(base, early)[0]
            if cache[fix_id] is not None:
                age = clock_check.utc_microseconds(target["time_stamp"]) - clock_check.utc_microseconds(early["time_stamp"])
                options[lag] = {"gps": cache[fix_id], "gps_id": fix_id, "age_us": age}
        if len(options) == 2:
            if not 0 < options["t3"]["age_us"] < options["t4"]["age_us"]:
                raise ValueError(f"Invalid fix ages for target {idx}")
            retained[idx] = options
    if found != ids:
        raise ValueError("The paired lag check could not join all original scored IDs")
    return retained


def _distribution(values):
    return {label: float(value) for label, value in zip(
        ("min", "p25", "median", "p75", "max"), np.percentile(values, [0, 25, 50, 75, 100]), strict=True)}


def _sweep_rows(data, cohort, models):
    pairs = _paired_fixes(data, set(map(int, cohort.ids)))
    indices = np.flatnonzero(np.isin(cohort.ids, list(pairs)))
    if len(cohort.ids) != 810 or len(indices) != 644 or len(np.unique(cohort.passes[indices])) != 8:
        raise ValueError("Original and matched Scenario 34 denominators differ")
    ids = cohort.ids[indices]
    passes = cohort.passes[indices]
    powers = cohort.power[indices]
    projection = models["projection"]
    selections = {}
    fixes = {lag: [pairs[i][lag] for i in ids] for lag in ("t4", "t3")}
    for lag, fix_rows in fixes.items():
        positions = replay.road_coordinates(fix_rows, projection)
        for method in METHODS:
            model = models["equal" if method == "equal_frequency" else method]
            bins = np.searchsorted(model["cuts"], positions, side="right")
            beam = np.asarray(model["beams"])[bins]
            if lag == "t3" and not np.array_equal(beam, cohort.commands[method][indices]):
                raise ValueError("The original policy must select the preferred t-3 fix on the intersection")
            selections[(method, lag)] = bins + 1, beam
    displacement = (np.array([r["gps"] for r in fixes["t3"]]) - np.array([r["gps"] for r in fixes["t4"]]))
    metres_along = (displacement * metre_scale(projection["center_lat_lon"][0])) @ np.asarray(projection["axis"])
    peaks = powers.max(axis=1)
    thresholds = peaks * 10 ** (-3 / 10)
    radio = powers[:, cohort.pair].max(axis=1)
    rows = []
    for j, idx in enumerate(ids):
        older, newer = fixes["t4"][j], fixes["t3"][j]
        r = {"target_id": int(idx), "pass_id": int(passes[j]), "target_utc_us": int(cohort.times_us[indices[j]]),
             "t4_gps_id": older["gps_id"], "t3_gps_id": newer["gps_id"],
             "t4_age_us": older["age_us"], "t3_age_us": newer["age_us"],
             "fix_separation_us": older["age_us"] - newer["age_us"], "t3_minus_t4_along_m": float(metres_along[j]),
             "peak_power": float(peaks[j]), "radio_power": float(radio[j]), "radio_miss": int(radio[j] < thresholds[j])}
        for method in METHODS:
            for lag in fixes:
                bins, beam = selections[(method, lag)]
                selected = powers[j, beam[j]]
                r.update({f"{method}_{lag}_segment": int(bins[j]), f"{method}_{lag}_beam": int(beam[j]),
                          f"{method}_{lag}_power": float(selected), f"{method}_{lag}_miss": int(selected < thresholds[j])})
            t4_miss, t3_miss = (r[f"{method}_{lag}_miss"] for lag in fixes)
            crossed = abs(r[f"{method}_t3_segment"] - r[f"{method}_t4_segment"])
            switched = int(r[f"{method}_t3_beam"] != r[f"{method}_t4_beam"])
            if (switched and not crossed) or (t4_miss != t3_miss and not switched):
                raise ValueError("Unchanged commands must return identical outcomes")
            r.update({f"{method}_boundaries_crossed": crossed, f"{method}_switched": switched,
                      f"{method}_repair": int(t4_miss and not t3_miss), f"{method}_new_miss": int(t3_miss and not t4_miss)})
        rows.append(r)
    return rows


def _counts(rows):
    counts = {"sweeps": len(rows), "radio_misses": sum(r["radio_miss"] for r in rows)}
    for method in METHODS:
        for suffix in ("switched", "repair", "new_miss", "t3_miss", "t4_miss"):
            key = f"{method}_{suffix}"
            counts[key] = sum(r[key] for r in rows)
        counts[f"{method}_sweeps_crossing_cut"] = sum(r[f"{method}_boundaries_crossed"] > 0 for r in rows)
        counts[f"{method}_boundaries_crossed"] = sum(r[f"{method}_boundaries_crossed"] for r in rows)
        delta = counts[f"{method}_t3_miss"] - counts[f"{method}_t4_miss"]
        if delta != counts[f"{method}_new_miss"] - counts[f"{method}_repair"]:
            raise ValueError("Paired miss decomposition failed")
        counts[f"{method}_delta_count"] = delta
    return counts


def analyze_lags(transfer_data, cohort, output):
    """Produce matching per-target, per-pass and overall results. Contrast is newer minus older."""
    if cohort.scenario != 34:
        raise ValueError("Lag replay requires the original Scenario 34 test cohort")
    data, output = Path(transfer_data), Path(output)
    models = verify_commitment(data, DEFAULT_OUTPUT, FREEZE_SHA)["models"]
    rows = _sweep_rows(data, cohort, models)
    pass_rows = []
    for pid in sorted({r["pass_id"] for r in rows}):
        subset = [r for r in rows if r["pass_id"] == pid]
        counts = _counts(subset)
        pass_rows.append({"pass_id": pid, **counts,
                          "median_fix_separation_us": float(np.median([r["fix_separation_us"] for r in subset])),
                          "median_t3_minus_t4_along_m": float(np.median([r["t3_minus_t4_along_m"] for r in subset]))})
    sizes = np.array([r["sweeps"] for r in pass_rows])
    deltas = np.array([[r[f"{m}_delta_count"] for m in METHODS] for r in pass_rows])
    protocol = json.loads((HERE / "protocol.json").read_text())
    estimates, lows, highs = confidence_bands(sizes, deltas, protocol, 34)
    totals = _counts(rows)
    summary = {"scenario": 34, "original_scored": len(cohort.ids), "totals": totals,
               "passes": len(pass_rows), "original_freeze_sha256": FREEZE_SHA,
               "definition": "t3_minus_t4 is the newer minus older fix. Repair and new miss describe changing t-4 to t-3.",
               "timing_us": {key: _distribution([r[key] for r in rows]) for key in ("t3_age_us", "t4_age_us", "fix_separation_us")},
               "signed_t3_minus_t4_along_m": _distribution([r["t3_minus_t4_along_m"] for r in rows]),
               "absolute_along_displacement_m": _distribution([abs(r["t3_minus_t4_along_m"]) for r in rows]),
               "inference": "Paired whole-pass bootstrap, common max-deviation radius across both encoder lag contrasts; nominal 95%.",
               "bootstrap_draws": protocol["bootstrap_draws"], "seed": protocol["bootstrap_seed_base"] + 34,
               "comparisons": {}}
    for j, method in enumerate(METHODS):
        delta = deltas[:, j]
        comparisons = {"t3_minus_t4_pp": float(100 * estimates[j]), "low_pp": float(100 * lows[j]),
                       "high_pp": float(100 * highs[j]), "equal_pass_weight_pp": float(100 * np.mean(delta / sizes)),
                       "newer_pass_wins": int((delta < 0).sum()), "older_pass_wins": int((delta > 0).sum()),
                       "tied_passes": int((delta == 0).sum())}
        summary["comparisons"][method] = comparisons
        for i, r in enumerate(pass_rows):
            r[f"omit_pass_{method}_delta_count"] = int(delta.sum() - delta[i])
            r[f"omit_pass_{method}_delta_pp"] = float(100 * (delta.sum() - delta[i]) / (sizes.sum() - sizes[i]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "lag_sweeps.csv", rows)
    write_csv(output / "lag_passes.csv", pass_rows)
    (output / "lag_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
