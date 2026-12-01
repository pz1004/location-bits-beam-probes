"""Rescore frozen receive commands with a half-minimum power correction."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baselines.location_bits import DEFAULT_DATA
from .. import scenario34_score
from ..acquisition_tracking.cohorts import load_cohort
from ..acquisition_tracking.replay import TRANSFER_DATA, write_json
from ..acquisition_tracking.tracker import POWER_RATIO
from ..all_pairs_review import read_rows
from ..budget_radio.replay import decode_gps
from ..followup_diagnostics.replay import archive_rows
from ..guided_probes.replay import SCENARIOS, original_hashes
from ..intervals import confidence_bands, difference_bands
from ..radio_selection.replay import sha256
from ..run import HERE, METHODS, write_csv
from . import hybrid_scores


FOLDER = Path(__file__).resolve().parent
GUIDED = HERE / "guided_probes/results"
BUDGET = HERE / "budget_radio/results"
# Budget two's primary power is already archived by the guided replay.
EXTRA_BUDGETS = [f"{method}_{b}" for method in METHODS for b in (0, 1, 3, 4)]
RADIO = ("fixed", "selected_radio")


def index_guided():
    """Authenticate the parent commands and index common retained powers by recording and target."""
    for path, expected in original_hashes().items():
        if sha256(HERE / path) != expected:
            raise ValueError(f"Changed parent archive: {path}")
    freeze_hash, name = (GUIDED / "freeze.sha256").read_text().split()
    freeze = json.loads((GUIDED / "freeze.json").read_text())
    if sha256(GUIDED / name) != freeze_hash or sha256(GUIDED / "actions.csv") != freeze["actions_sha256"]:
        raise ValueError("Changed guided freeze or commands")
    budget_hash = json.loads((BUDGET / "audit.json").read_text())["result_digests"]["sweeps.csv"]
    if sha256(BUDGET / "sweeps.csv") != budget_hash:
        raise ValueError("Changed archived budget commands")

    actions = {(int(r["scenario"]), int(r["id"]), r["encoder"]): r for r in read_rows(GUIDED / "actions.csv")}
    indexed = {}
    for r in read_rows(GUIDED / "sweeps.csv"):
        key = int(r["scenario"]), int(r["id"]), r["encoder"]
        original = actions[key]
        if key in indexed or any(r[field] != value for field, value in original.items()):
            raise ValueError(f"Guided actions differ at {key}")
        indexed[key] = r
    return indexed


def extract_features(args, guided, hybrid):
    """Keep the original RF commands. Use the 64 beams to measure the sweep minimum and peak."""
    rows = []
    models = json.loads((HERE / "results/policies.json").read_text())["scenarios"]
    for sc in SCENARIOS:
        cohort = load_cohort(sc, "test", args.position_data, args.transfer_data)
        peak = cohort.power.max(axis=1)
        minimum = cohort.power.min(axis=1)
        if sc != 34:
            commands, raw = decode_gps(args.position_data, sc, models[str(sc)], cohort)
            budget = archive_rows(BUDGET / "sweeps.csv", cohort)
            for key, command in commands.items():
                np.testing.assert_array_equal(command, [int(r[key + "_beam"]) for r in budget])
                np.testing.assert_array_equal(raw[key], [int(r[key]) for r in budget])
        for i, (target, pid) in enumerate(zip(cohort.ids, cohort.passes, strict=True)):
            v = cohort.power[i]
            for method in METHODS:
                trace = hybrid[sc, int(pid), int(target), method]
                for arm in ("hybrid", "matched", "selected"):
                    expected = max(v[int(trace[arm + "_1"])], v[int(trace[arm + "_2"])])
                    if expected != float(trace[arm + "_power"]):
                        raise ValueError(f"Changed {arm} retained power at {sc}/{target}/{method}")
                a = guided[sc, int(target), method]
                if int(a["pass_id"]) != pid or int(a["first"]) != cohort.commands[method][i]:
                    raise ValueError(f"Changed pass or GPS command for target {sc}/{target}")
                fields = {"first_power": ("first",), "second_power": ("second",),
                          "guided_power": ("first", "second"), "same_menu_pair_power": ("control_1", "control_2"),
                          "fixed_power": ("fixed_1", "fixed_2"), "selected_radio_power": ("selected_1", "selected_2")}
                for power_name, beam_fields in fields.items():
                    if max(v[int(a[k])] for k in beam_fields) != float(a[power_name]):
                        raise ValueError(f"Archived {power_name} differs at {sc}/{target}/{method}")
                if peak[i] != float(a["peak_power"]):
                    raise ValueError(f"Changed peak at {sc}/{target}")
            row = dict(scenario=sc, id=int(target), pass_id=int(pid), min_power=float(minimum[i]), peak_power=float(peak[i]))
            for key in EXTRA_BUDGETS:
                row[key] = float(v[commands[key][i]]) if sc != 34 else ""
            rows.append(row)
    return rows


def retained_powers(rows, guided, sc):
    """Join by original target identity and confirm raw binary outcomes before rescoring."""
    powers = {}
    for method in METHODS:
        arm = [guided[sc, int(r["id"]), method] for r in rows]
        if any(int(a["pass_id"]) != int(r["pass_id"]) or float(a["peak_power"]) != float(r["peak_power"])
               for a, r in zip(arm, rows, strict=True)):
            raise ValueError(f"Mismatched sweep extrema or passes for {sc}/{method}")
        choices = ((method, "first_power", "parent_miss"), ("guided_" + method, "guided_power", "guided_miss"),
                   ("same_menu_" + method, "same_menu_pair_power", "same_menu_pair_miss"),
                   ("fixed", "fixed_power", "fixed_miss"), ("selected_radio", "selected_radio_power", "selected_radio_miss"))
        peak = np.array([float(r["peak_power"]) for r in rows])
        for name, field, flag in choices:
            values = np.array([float(a[field]) for a in arm])
            np.testing.assert_array_equal(values < peak * POWER_RATIO, [int(a[flag]) for a in arm])
            if name in powers:
                np.testing.assert_array_equal(powers[name], values)
            powers[name] = values
    return powers


def rates_by_pass(flags, groups, pass_count):
    totals = np.zeros((pass_count, flags.shape[1]), dtype=int)
    np.add.at(totals, groups, flags)
    return totals


def budget_results(sc, rows, peak, floor, retained, groups, sizes, protocol):
    """Repeat the original 15-contrast family against fixed radio on each same-epoch recording."""
    choices = [retained["fixed"]]
    for method in METHODS:
        for b in protocol["bits"]:
            choices.append(retained[method] if b == 2 else np.array([float(r[f"{method}_{b}"]) for r in rows]))
    commands = np.column_stack(choices)
    if np.any(commands < 2 * floor[:, None]) or np.any(commands > peak[:, None]) or not np.isfinite(commands).all():
        raise ValueError("Invalid budget command's retained power")
    output = []
    for label, offset in (("raw", np.zeros_like(floor)), ("half_min", floor)):
        flags = commands - offset[:, None] < (peak - offset)[:, None] * POWER_RATIO
        counts = rates_by_pass(flags, groups, len(sizes))
        if label == "raw":
            published = [r for r in read_rows(HERE / "results/pass_misses.csv") if int(r["scenario"]) == sc]
            names = ["radio", *(f"{method}_{b}" for method in METHODS for b in protocol["bits"])]
            np.testing.assert_array_equal(sizes, [int(r["frames"]) for r in published])
            np.testing.assert_array_equal(counts, [[int(r[k]) for k in names] for r in published])
        estimate, low, high = difference_bands(sizes, counts, protocol, sc)
        for j, encoder in enumerate(METHODS):
            for i, b in enumerate(protocol["bits"]):
                column = 1 + len(protocol["bits"]) * j + i
                output.append(dict(scenario=sc, scoring=label, encoder=encoder, bits=b, sweeps=int(sizes.sum()),
                                   passes=len(sizes), fixed=int(counts[:, 0].sum()), gps=int(counts[:, column].sum()),
                                   gps_minus_fixed_pp=100 * estimate[j, i], low_pp=100 * low[j, i], high_pp=100 * high[j, i]))
    return output


def descriptive(peak, chosen, floor):
    if (not np.isfinite(chosen).all() or np.any(chosen < 2 * floor) or np.any(chosen > peak)
            or np.any(peak <= 0) or not np.isfinite(peak).all() or np.any(floor < 0) or not np.isfinite(floor).all()):
        raise ValueError("Invalid measured power")
    stats, flags = {}, {}
    for label, offset in (("raw", 0), ("half_min", floor)):
        selected = chosen - offset
        peak_adjusted = peak - offset
        flags[label] = selected < peak_adjusted * POWER_RATIO
        # A positive peak over a zero chosen power has infinite loss; keep such targets in the denominator.
        ratio = np.divide(peak_adjusted, selected, where=selected > 0, out=np.full_like(chosen, np.inf))
        stats[label + "_misses"] = int(flags[label].sum())
        stats[label + "_zero_retained"] = int((selected == 0).sum())
        stats[label + "_mean_db"] = float(np.mean(10 * np.log10(ratio)))
        stats[label + "_db_of_mean_ratio"] = float(10 * np.log10(ratio.mean()))
    stats["new_misses"] = int((flags["half_min"] & ~flags["raw"]).sum())
    stats["repairs"] = int((flags["raw"] & ~flags["half_min"]).sum())
    if stats["repairs"]:
        raise ValueError("A nonnegative common subtraction cannot improve a beam's loss")
    return stats, flags


def contrast_rows(sc, scores, groups, sizes, protocol):
    output = []
    for scoring in ("raw", "half_min"):
        for probes, prefix in ((1, ""), (2, "guided_")):
            for radio in RADIO:
                differences = np.column_stack([scores[prefix + method][scoring].astype(int) - scores[radio][scoring]
                                                for method in METHODS])
                counts = rates_by_pass(differences, groups, len(sizes))
                estimate, low, high = confidence_bands(sizes, counts, protocol, sc)
                across = dict(protocol, confidence=1 - 0.05 / len(SCENARIOS))
                _, low_all, high_all = confidence_bands(sizes, counts, across, sc)
                for j, method in enumerate(METHODS):
                    output.append(dict(scenario=sc, scoring=scoring, encoder=method, probes=probes, radio=radio,
                                       sweeps=int(sizes.sum()), passes=len(sizes), difference_pp=100 * estimate[j],
                                       low_pp=100 * low[j], high_pp=100 * high[j],
                                       adjusted_low_pp=100 * low_all[j], adjusted_high_pp=100 * high_all[j]))
    return output


def blind_family(rows, scores, groups, pass_ids, sizes):
    actions = {int(a["id"]): a for a in read_rows(HERE / "scenario34_results/score/target_outcomes.csv")}
    ordered = [{k: int(actions[int(r["id"])][k]) for k in ("pass_id", "learned", "equal", "radio_1", "radio_2")}
               for r in rows]
    np.testing.assert_array_equal([a["pass_id"] for a in ordered], [int(r["pass_id"]) for r in rows])
    results = {}
    for scoring in ("raw", "half_min"):
        flags = np.column_stack([scores[k][scoring] for k in ("learned", "equal_frequency", "fixed")])
        totals = rates_by_pass(flags, groups, len(pass_ids))
        pass_rows = [dict(pass_id=int(p), scored=int(n), learned_minus_equal_count=int(l - e),
                          learned_minus_radio_count=int(l - f)) for p, n, (l, e, f) in zip(pass_ids, sizes, totals, strict=True)]
        bands = scenario34_score.comparisons(pass_rows, ordered, flags)
        results[scoring] = {k: bands[k] for k in ("nominal_bootstrap", "conservative")}
    original = json.loads((HERE / "scenario34_results/score/results.json").read_text())
    if any(value != original[k] for k, value in results["raw"].items()):
        raise ValueError("Original Scenario 34 intervals did not reproduce")
    return results


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.output}")
    specification = json.loads((FOLDER / "protocol.json").read_text())
    for relative, digest in specification["sources_sha256"].items():
        if sha256(HERE / relative) != digest:
            raise ValueError(f"Changed frozen power source: {relative}")
    guided = index_guided()
    hybrid = hybrid_scores.index_traces()
    features = (read_rows(FOLDER / "results/sweep_features.csv") if args.archived_features
                else extract_features(args, guided, hybrid))
    keys = {(int(r["scenario"]), int(r["id"])) for r in features}
    if len(keys) != len(features) or {(sc, target, m) for sc, target in keys for m in METHODS} != set(guided):
        raise ValueError("The feature rows differ from the complete guided cohort")
    protocol = json.loads((HERE / "protocol.json").read_text())
    tables = {"sweep_features": features, "sweep_flags": [], "policies": [], "passes": [],
              "contrasts": [], "budget_contrasts": [], "scenario34_flatness": []}
    for sc in SCENARIOS:
        rows = [r for r in features if int(r["scenario"]) == sc]
        pass_ids, groups, sizes = np.unique([int(r["pass_id"]) for r in rows], return_inverse=True, return_counts=True)
        floor = np.array([float(r["min_power"]) / 2 for r in rows])
        peak = np.array([float(r["peak_power"]) for r in rows])
        retained = retained_powers(rows, guided, sc)
        scores = {}
        sweep_flags = [{k: int(r[k]) for k in ("scenario", "id", "pass_id")} for r in rows]
        for name, chosen in retained.items():
            stats, scores[name] = descriptive(peak, chosen, floor)
            tables["policies"].append(dict(scenario=sc, policy=name, sweeps=len(rows), passes=len(pass_ids), **stats))
            raw, corrected = scores[name]["raw"], scores[name]["half_min"]
            for i, record in enumerate(sweep_flags):
                record["raw_" + name] = int(raw[i])
                record["half_min_" + name] = int(corrected[i])
            counts = rates_by_pass(np.column_stack((raw, corrected)), groups, len(pass_ids))
            for p, n, (old, new) in zip(pass_ids, sizes, counts, strict=True):
                tables["passes"].append(dict(scenario=sc, pass_id=int(p), policy=name, sweeps=int(n),
                                             raw_misses=int(old), half_min_misses=int(new), new_misses=int(new - old)))
        tables["sweep_flags"].extend(sweep_flags)
        tables["contrasts"].extend(contrast_rows(sc, scores, groups, sizes, protocol))
        if sc != 34:
            tables["budget_contrasts"].extend(budget_results(sc, rows, peak, floor, retained, groups, sizes, protocol))
        else:
            blind = blind_family(rows, scores, groups, pass_ids, sizes)
            flat = 2 * floor >= peak * 10 ** (-6 / 10)
            for label, keep in (("all_64_within_6db", flat), ("other_sweeps", ~flat)):
                gps, radio = scores["learned"]["raw"][keep], scores["fixed"]["raw"][keep]
                tables["scenario34_flatness"].append(dict(group=label, passes=len(np.unique(groups[keep])),
                    sweeps=int(keep.sum()), learned_misses=int(gps.sum()), fixed_misses=int(radio.sum()),
                    excess_misses=int(gps.sum() - radio.sum()), learned_wins=int((~gps & radio).sum()),
                    radio_wins=int((gps & ~radio).sum())))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        stage = Path(work) / "results"
        stage.mkdir()
        for name, rows in tables.items():
            write_csv(stage / (name + ".csv"), rows)
        if sha256(stage / "sweep_features.csv") != specification["sweep_features_sha256"]:
            raise ValueError("Archived target extrema or retained budget powers differ from the verified measurements")
        hybrid_scores.write_reports(stage, features, hybrid, guided)
        write_json(stage / "scenario34_intervals.json", blind)
        stage.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer-data", type=Path, default=TRANSFER_DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archived-features", action="store_true",
                        help="Use archived sweep extrema and retained budget powers for an offline replay")
    run(parser.parse_args())
