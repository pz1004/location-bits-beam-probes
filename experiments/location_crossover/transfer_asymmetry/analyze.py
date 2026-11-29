"""Diagnose the two completed reciprocal tests without fitting or changing either policy."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..intervals import confidence_bands
from ..run import write_csv
from ..transfer_32_33 import replay as forward
from ..transfer_33_32 import replay as reverse

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text())


def integer_rows(path):
    with path.open(newline="") as stream:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def load_run(data, train, test):
    folder = HERE.parent / f"transfer_{train}_{test}" / "results"
    freeze = read_json(folder / "freeze.json")
    result = read_json(folder / "results.json")
    if (forward.digest(folder / "freeze.json") != result["freeze_sha256"]
            or forward.digest(folder / "actions.csv") != freeze["action_sha256"]):
        raise ValueError(f"Frozen commitment failed for {train} to {test}")
    windows = reverse.gps_windows(data, test)
    plan = integer_rows(folder / "actions.csv")
    if plan != list(forward.actions(windows, freeze["models"])):
        raise ValueError("Replayed beam choices differ from the pre-scoring actions")
    rows, powers = reverse.common_cohort(data, test, windows)
    by_id = {a["id"]: a for a in plan}
    chosen = [by_id[r["id"]] for r in rows]
    return freeze["models"], rows, powers, chosen, integer_rows(folder / "pass_misses.csv"), result


def missed(powers, actions):
    fields = ("learned", "equal", "radio_1", "radio_2")
    slots = np.array([[row[k] for k in fields] for row in actions])
    selected = np.take_along_axis(powers, slots, axis=1)
    limit = powers.max(axis=1) * 10 ** (-forward.PROTOCOL["failure_threshold_db"] / 10)
    return np.column_stack((selected[:, :2], selected[:, 2:].max(axis=1))) < limit[:, None]


def tally(outcomes):
    row = {"frames": len(outcomes)}
    for i, name in enumerate(("learned", "equal", "radio")):
        row[name + "_misses"] = int(np.sum(outcomes[:, i]))
    for i, name in enumerate(("equal", "radio"), start=1):
        extra = int(np.sum(outcomes[:, 0] & ~outcomes[:, i]))
        saved = int(np.sum(~outcomes[:, 0] & outcomes[:, i]))
        row.update({f"learned_only_vs_{name}": extra, f"{name}_only_vs_learned": saved,
                    f"learned_minus_{name}": extra - saved})
    return row


def membership(rows, model, method):
    position = forward.road_coordinates(rows, model["projection"])
    return np.searchsorted(model[method]["cuts"], position, side="right") + 1


def leave_out(pass_rows, test, original):
    counts = np.array([[r[k] for k in ("frames", "learned_minus_radio", "learned_minus_equal")] for r in pass_rows])
    results = []
    for omit in [None, *(r["pass_id"] for r in pass_rows)]:
        keep = np.array([r["pass_id"] != omit for r in pass_rows])
        bands = 100 * np.asarray(confidence_bands(counts[keep, 0], counts[keep, 1:], forward.PROTOCOL, test)).T
        record = {"omitted_pass": "none" if omit is None else omit, "remaining_passes": int(keep.sum()),
                  "remaining_frames": int(counts[keep, 0].sum())}
        for name, (point, low, high) in zip(("radio", "equal"), bands, strict=True):
            for k, value in zip(("diff_pp", "ci_low_pp", "ci_high_pp"), (point, low, high), strict=True):
                record[f"learned_minus_{name}_{k}"] = float(value)
                if omit is None and abs(value - original[f"learned_minus_{name}"][k]) > 1e-10:
                    raise ValueError("Full-sample CI differs from the published replay")
        record.update({"beats_equal": bool(bands[1, 2] < 0), "matches_radio": bool(bands[0, 2] <= 0),
                       "radio_has_lower_risk": bool(bands[0, 1] > 0)})
        results.append(record)
    return results


def analyze(data, out):
    forward_files = forward.locked_files(data)
    reverse_files = reverse.files_at_freeze(data)
    for folder, expected in ((forward.HERE, forward_files), (reverse.HERE, reverse_files)):
        if read_json(folder / "results/freeze.json")["code_and_input_sha256"] != expected:
            raise ValueError("Experimental inputs changed since the policy freeze")
    by_test = {test: load_run(data, train, test) for train, test in ((32, 33), (33, 32))}
    common_model = by_test[33][0]  # Scenario 32 equal-frequency boundaries for both target recordings.
    tables = {k: [] for k in ("by_pass", "by_segment", "pass_segments", "joint_segments",
                               "common_road", "source_segments", "support", "leave_one_pass_out")}
    for train, test in ((32, 33), (33, 32)):
        models, rows, power, actions, published_passes, original = by_test[test]
        failures = missed(power, actions)
        ids = np.array([r["pass_id"] for r in rows])
        segment = membership(rows, models, "learned")
        equal = membership(rows, models, "equal")
        common = membership(rows, common_model, "equal")
        target_fit = by_test[train][0]
        target_fit_failures = missed(power, list(forward.actions(rows, target_fit)))
        source_rows, source_power = by_test[train][1:3]
        source_segment = membership(source_rows, models, "learned")
        source_failures = missed(source_power, list(forward.actions(source_rows, models)))
        pass_rows = []
        for pid in np.unique(ids):
            use = ids == pid
            pass_rows.append({"pass_id": int(pid), **tally(failures[use])})
            for s in range(1, 5):
                tables["pass_segments"].append({"train": train, "test": test, "pass_id": int(pid), "segment": s,
                                                **tally(failures[use & (segment == s)])})
        for r, saved in zip(pass_rows, published_passes, strict=True):
            if any(r[k] != saved[k] for k in ("pass_id", "frames")) or any(
                    r[m + "_misses"] != saved[m] for m in forward.METHODS):
                raise ValueError("Pass totals differ from original replay")
        tables["by_pass"].extend({"train": train, "test": test, **r} for r in pass_rows)
        for s in range(1, 5):
            base = {"train": train, "test": test, "segment": s, "learned_beam": models["learned"]["beams"][s-1]}
            tables["by_segment"].append({**base, **tally(failures[segment == s])})
            tables["source_segments"].append({**base, **tally(source_failures[source_segment == s])})
            band = common == s
            band_actions = [a for a, include in zip(actions, band, strict=True) if include]
            common_row = {"train": train, "test": test, "s32_quartile": s, **tally(failures[band])}
            for name in ("learned", "equal"):
                command_counts = Counter(a[name] for a in band_actions)
                common_row[name + "_beam_counts"] = json.dumps(dict(sorted(command_counts.items())))
            for i, name in enumerate(("learned", "equal", "radio")):
                common_row["in_sample_" + name + "_misses"] = int(target_fit_failures[band, i].sum())
            tables["common_road"].append(common_row)
            for e in range(1, 5):
                use = (segment == s) & (equal == e)
                if np.any(use):
                    tables["joint_segments"].append({**base, "equal_segment": e,
                                                     "equal_beam": models["equal"]["beams"][e-1],
                                                     **tally(failures[use])})
        x_source = forward.road_coordinates(source_rows, models["projection"])
        x_test = forward.road_coordinates(rows, models["projection"])
        outside = (x_test < x_source.min()) | (x_test > x_source.max())
        for label, mask in (("within_source_range", ~outside), ("outside_source_range", outside)):
            tables["support"].append({"train": train, "test": test, "projected_position": label,
                                      **tally(failures[mask])})
        for r in leave_out(pass_rows, test, original["simultaneous_95_percent"]):
            tables["leave_one_pass_out"].append({"train": train, "test": test, **r})
    out.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        write_csv(out / (name + ".csv"), records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=forward.DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    analyze(args.data, args.output)
