"""Sensitivity to the native Scenario 2 sequence boundary inside the derived release's group 28."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from baselines.location_bits import DEFAULT_DATA, load_array
from ..acquisition_tracking import cohorts, tracker
from ..all_pairs_review import read_rows
from ..budget_radio.inference import bonferroni_bands
from ..budget_radio.replay import decode_gps, verified_sources
from ..followup_diagnostics.scenario2_clock import MANIFEST_SHA, ROOT
from ..intervals import confidence_bands, crossover, difference_bands
from ..run import HERE, METHODS, write_csv

DEFAULT_NATIVE = Path.home() / ".cache/ai-beamforming/deepsense-transfer/2/scenario2.zip"


def native_sequences(native, released):
    if native.suffix == ".zip":
        with ZipFile(native) as z:
            metadata = z.read(str(ROOT / "scenario2.csv"))
    else:
        metadata = native.read_bytes()
    if hashlib.sha256(metadata).hexdigest() != MANIFEST_SHA:
        raise ValueError("Scenario 2 native manifest digest differs from the audited release")
    rows = list(csv.DictReader(metadata.decode().splitlines()))
    indices = np.array([int(r["index"]) - 1 for r in rows])
    groups = np.array([int(r["seq_index"]) for r in rows])
    np.testing.assert_array_equal(indices, np.arange(len(released)))
    join = read_rows(HERE / "followup_diagnostics/results/scenario2_row_join.csv")
    for field, expected in (("gathered_row", indices), ("native_index", indices + 1),
                            ("gathered_pass", released), ("native_sequence", groups)):
        np.testing.assert_array_equal([int(r[field]) for r in join], expected)
    native_boundaries = np.flatnonzero(np.diff(groups)) + 1
    release_boundaries = np.flatnonzero(np.diff(released)) + 1
    np.testing.assert_array_equal(np.setdiff1d(native_boundaries, release_boundaries), [2471])
    np.testing.assert_array_equal(np.setdiff1d(release_boundaries, native_boundaries), [])
    np.testing.assert_array_equal(groups[released < 25], released[released < 25])
    partition = Counter(groups[released == 28])
    if partition != {28: 89, 29: 69}:
        raise ValueError(f"Unexpected mapping for released group 28: {partition}")
    return groups


def cluster_analysis(case, groups, gps, fixed, trace, protocol):
    bits = protocol["bits"]
    keys = [f"{m}_{b}" for m in METHODS for b in bits if m == METHODS[0] or b]
    cluster_ids, sizes = np.unique(groups, return_counts=True)
    per_group = [{k: int(v[groups == pid].sum()) for k, v in gps.items()} for pid in cluster_ids]
    fixed_counts = np.array([int(fixed[groups == pid].sum()) for pid in cluster_ids])
    radio_counts = np.array([int(trace["missed"][groups == pid].sum()) for pid in cluster_ids])
    delta = np.array([[row[k] for k in keys] for row in per_group]) - radio_counts[:, None]
    all_keys = [f"{m}_{b}" for m in METHODS for b in bits]
    original_counts = np.column_stack([fixed_counts, [[row[k] for k in all_keys] for row in per_group]])
    entry = np.r_[True, np.diff(groups) != 0]
    phases = []
    for phase, mask in (("cluster_first_target", entry), ("continuation", ~entry)):
        row = {"case": case, "phase": phase, "sweeps": int(mask.sum()), "radio_restarts": int(trace["startup"][mask].sum()),
               "fixed": int(fixed[mask].sum()), "selected": int(trace["missed"][mask].sum())}
        phases.append({**row, **{m: int(gps[f"{m}_2"][mask].sum()) for m in METHODS}})
    summaries, contrasts = [], []
    for scope, n in (("within", 1), ("seven_recording_adjusted", len(protocol["scenarios"]))):
        config = dict(protocol, confidence=1 - .05/n)
        est, lo, hi = confidence_bands(sizes, delta, config, 2)
        bonlo, bonhi = bonferroni_bands(sizes, delta, protocol, 2, n)
        fest, flo, fhi = difference_bands(sizes, original_counts, config, 2)
        for mi, m in enumerate(METHODS):
            use = [keys.index(f"{m}_{b}" if b else keys[0]) for b in bits]
            for comp, effect, lows, highs in (("selected", est[use], lo[use], hi[use]),
                                              ("selected_contrast_specific", est[use], bonlo[use], bonhi[use]),
                                              ("fixed_original_family", fest[mi], flo[mi], fhi[mi])):
                common = {"case": case, "clusters": len(sizes), "family": scope, "comparator": comp, "encoder": m}
                summaries.append({**common, "observed_bits": crossover(effect, bits, 0),
                                  "qualifying_bits": crossover(highs, bits, 0)})
                reference = fixed_counts if comp == "fixed_original_family" else radio_counts
                for b, e, low, high in zip(bits, effect, lows, highs, strict=True):
                    pass_differences = np.array([row[f"{m}_{b}"] for row in per_group]) - reference
                    contrasts.append({**common, "bits": b, "sweeps": int(sizes.sum()),
                                      "gps_misses": int(gps[f"{m}_{b}"].sum()),
                                      "radio_misses": int(reference.sum()),
                                      "gps_win_groups": int((pass_differences < 0).sum()),
                                      "tied_groups": int((pass_differences == 0).sum()),
                                      "radio_win_groups": int((pass_differences > 0).sum()),
                                      "difference_pp": 100 * e, "low_pp": 100 * low, "high_pp": 100 * high})
    return summaries, contrasts, phases


def run(data, native, output):
    if output.exists():
        raise FileExistsError(f"Supply a new output directory: {output}")
    plan = json.loads((HERE / "budget_radio/protocol.json").read_text())
    protocol, maps, modes, rules = verified_sources(plan)
    cohort = cohorts.load_cohort(2, "test", data, None)
    if modes["2"]["mode"] != "63" or rules["2"]["depth"] != 63:
        raise ValueError("Unexpected Scenario 2 radio mode")
    grouped = native_sequences(native, load_array(data, 2, "seq_index"))[cohort.ids]
    commands, gps = decode_gps(data, 2, maps["2"], cohort)
    fixed = cohort.power[:, cohort.pair].max(axis=1) < tracker.POWER_RATIO * cohort.power.max(axis=1)
    original = tracker.score_tracker(rules["2"], cohort.power, cohort.ids, cohort.passes)
    reset = tracker.score_tracker(rules["2"], cohort.power, cohort.ids, grouped)
    audit = tracker.verify_tracker(rules["2"], cohort.power, cohort.ids, grouped)
    prior = [r for r in read_rows(HERE / "budget_radio/results/sweeps.csv") if r["scenario"] == "2"]
    changed_sweeps = []
    for i, (r, index) in enumerate(zip(prior, cohort.ids, strict=True)):
        compare = {"id": index, "pass_id": cohort.passes[i], "fixed": fixed[i], "selected_radio": original["missed"][i],
                   "selected_1": original["first"][i], "selected_2": original["second"][i]}
        for key, beam in commands.items():
            compare[key+"_beam"], compare[key] = beam[i], gps[key][i]
        if any(int(r[k]) != int(v) for k, v in compare.items()):
            raise ValueError(f"Original actions or scores differed on ID {index}")
        changed_sweeps.append({
            "release_row": int(index), "native_index": int(index+1), "release_group": int(cohort.passes[i]),
            "native_sequence": int(grouped[i]), "release_restart": int(original["startup"][i]),
            "native_restart": int(reset["startup"][i]), "release_beam1": int(original["first"][i]),
            "release_beam2": int(original["second"][i]), "native_beam1": int(reset["first"][i]),
            "native_beam2": int(reset["second"][i]), "release_radio_missed": int(original["missed"][i]),
            "native_radio_missed": int(reset["missed"][i]), "fixed_missed": int(fixed[i]),
            "equal_two_bit_missed": int(gps["equal_frequency_2"][i]), "learned_two_bit_missed": int(gps["learned_2"][i]),
        })
    cases = (("released_groups_released_actions", cohort.passes, original),
             ("native_sequences_released_actions", grouped, original),
             ("native_sequences_native_reset", grouped, reset))
    reports = [[], [], []]
    for case, groups, trace in cases:
        for rows, part in zip(reports, cluster_analysis(case, groups, gps, fixed, trace, protocol), strict=True):
            rows.extend(part)
    diff = (original["first"] != reset["first"]) | (original["second"] != reset["second"])
    metadata = {
        "native_manifest_sha256": MANIFEST_SHA,
        "training_pass_ids_identical": True,
        "release_group_28_native_sequences": {"28": 89, "29": 69},
        "first_row_of_extra_native_sequence_0based": 2471,
        "training_selected_depth": rules["2"]["depth"], "test_sweeps": len(cohort.ids),
        "ordered_radio_commands_changed": int(diff.sum()),
        "first_last_changed_release_rows": [int(cohort.ids[diff][0]), int(cohort.ids[diff][-1])],
        "radio_new_misses": int((reset["missed"] & ~original["missed"]).sum()),
        "radio_repairs": int((~reset["missed"] & original["missed"]).sum()),
        "native_reset_trace_verification": audit}
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        tmp = Path(temp) / "replay"
        tmp.mkdir()
        for name, rows in zip(("crossovers", "contrasts", "phases"), reports, strict=True):
            write_csv(tmp / f"{name}.csv", rows)
        write_csv(tmp / "sweeps.csv", changed_sweeps)
        (tmp / "audit.json").write_text(json.dumps(metadata, indent=2)+"\n")
        tmp.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--native", type=Path, default=DEFAULT_NATIVE, help="Native Scenario 2 zip or scenario2.csv")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.position_data, args.native, args.output)
