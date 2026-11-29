"""RF-blind pass and window inventory using native metadata and the challenge index.

Run from the repository root with --fetch-manifest to fetch the individual
native manifest. The challenge CSV location is the same as for the 32/33 audit.
No sensor measurements, beam labels, or GPS text files are opened.
"""
import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from .transfer_32_33 import clock_check

HERE = Path(__file__).resolve().parent
MEMBER_URL = ("https://api.kaggle.com/v1/datasets/download/haythemkrid/deepsense6g-scenario-34/"
              + quote("scenario34_new/scenario34/scenario34.csv", safe=""))
NATIVE_SHA256 = "1c36c47de4042413d3bad9c2dc6b395519b4b912e30c4ddd69d5bbd6a93dd993"


def flag_eligible(row):
    return (row["unit2_mode_fix_type"] != "" and float(row["unit2_mode_fix_type"]) in (2, 3)
            and float(row["unit2_interpolated_position"]) == 0)


def inventory(native_path, challenge_path):
    native_sha = hashlib.sha256(native_path.read_bytes()).hexdigest()
    if native_sha != NATIVE_SHA256:
        raise ValueError("Native metadata differs from the planning inventory")
    challenge_sha = hashlib.sha256(challenge_path.read_bytes()).hexdigest()
    expected = json.loads((clock_check.HERE / "protocol.json").read_text())["challenge_sha256"]
    if challenge_sha != expected:
        raise ValueError("Challenge window index differs from the 32/33 study")
    rows = list(clock_check.projected_records(native_path, clock_check.NATIVE_COLUMNS))
    for key in ("index", "unit1_radar", "unit2_loc", "unit1_pwr_60ghz"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate native {key}")
    native = {Path(r["unit1_radar"]): r for r in rows}
    pass_order = [int(r["seq_index"]) for r in rows]
    if pass_order != sorted(pass_order):
        raise ValueError("Pass IDs not chronological")
    ids = [int(r["index"]) for r in rows]
    if any(a >= b for a, b in zip(ids, ids[1:])):
        raise ValueError("Native IDs out of order")
    clocks = [clock_check.utc_microseconds(r["time_stamp"]) for r in rows]
    if any(a > b for a, b in zip(clocks, clocks[1:])):
        raise ValueError("Native clock regressed")
    groups = sorted(set(pass_order))
    pass_sizes = Counter(pass_order)
    boundary = 3 * len(groups) // 4
    target_ids, count, leads = set(), Counter(), defaultdict(list)
    source_slots = defaultdict(Counter)
    eligible_epochs = defaultdict(list)
    for sample in clock_check.projected_records(challenge_path, clock_check.CHALLENGE_COLUMNS):
        paths = [Path(sample[k]) for k in clock_check.RADAR_SLOTS]
        prefixes = {Path(value).parts[0] for value in sample.values()}
        if "scenario34" not in prefixes:
            continue
        if prefixes != {"scenario34"}:
            raise ValueError("Mixed-scenario window")
        slots = [native[p.relative_to("scenario34")] for p in paths]
        if Path(sample["unit1_pwr_60ghz"]) != Path("scenario34") / slots[-1]["unit1_pwr_60ghz"]:
            raise ValueError("Fifth radar slot and target RF path disagree")
        slot_ids = [int(r["index"]) for r in slots]
        if any(b - a != 2 for a, b in zip(slot_ids, slot_ids[1:])):
            raise ValueError("Unexpected challenge-to-native stride")
        target = int(slots[-1]["index"])
        group = int(slots[-1]["seq_index"])
        times = [clock_check.utc_microseconds(r["time_stamp"]) for r in slots]
        if (target in target_ids or any(x >= y for x, y in zip(times, times[1:]))
                or any(int(r["seq_index"]) != group for r in slots)):
            raise ValueError(f"Invalid pass, time or duplicated target for {target}")
        for j, r in enumerate(slots[:2]):
            if Path(sample[f"unit2_loc_{j+1}"]) != Path("scenario34") / r["unit2_loc"]:
                raise ValueError(f"GPS path disagrees with native slot for {target}")
        target_ids.add(target)
        count[group] += 1
        for j in (1, 0):
            if flag_eligible(slots[j]):
                leads[group].append(times[-1] - times[j])
                source_slots[group]["t-3" if j else "t-4"] += 1
                eligible_epochs[group].append(times[-1])
                break
    split = {}
    for side, passes in (("fit", groups[:boundary]), ("test", groups[boundary:])):
        lag = [t for p in passes for t in leads[p]]
        native_times = [t for p, t in zip(pass_order, clocks) if p in passes]
        split[side] = {
            "pass_ids": passes, "native_samples": sum(pass_sizes[p] for p in passes),
            "challenge_targets": sum(count[p] for p in passes), "flag_eligible_targets": len(lag),
            "passes_with_flag_eligible_targets": sum(bool(leads[p]) for p in passes),
            "grouped_utc_lead_us_min_median_max": [min(lag),statistics.median(lag),max(lag)] if lag else [],
            "chosen_slot_by_flags": {slot: sum(source_slots[p][slot] for p in passes)
                                     for slot in ("t-3", "t-4")},
            "native_grouped_utc_span_us": native_times[-1] - native_times[0],
            "adjacent_native_time_ties": sum(a == b for a, b in zip(native_times, native_times[1:])),
            "time_groups_with_multiple_flag_eligible_targets": sum(
                n > 1 for p in passes for n in Counter(eligible_epochs[p]).values()),
        }
    first_test = pass_order.index(groups[boundary])
    split_gap = clocks[first_test] - clocks[first_test - 1]
    if split_gap <= 0:
        raise ValueError("Fit and test overlap in grouped time")
    return {
        "scenario": 34, "freeze_scope": "Planning inventory. Sensor values, beam labels and powers were excluded from calculations.",
        "native_member": MEMBER_URL, "native_sha256": native_sha,
        "challenge_sha256": challenge_sha, "native_rows": len(rows), "challenge_targets": len(target_ids),
        "rule": "Earliest floor(3G/4) whole released native pass IDs fit; final passes test. "
                "Prefer slot t-3, then t-4, with raw 2-D or 3-D GPS flags and increasing within-pass grouped UTC.",
        "split": split, "passes_meet_eight_pass_metadata_screen": split["test"]["passes_with_flag_eligible_targets"] >= 8,
        "joins": {"verified_fifth_slot_rf_paths": len(target_ids), "native_id_stride_per_slot": 2,
                  "split_gap_grouped_utc_us": split_gap,
                  "adjacent_native_time_ties": sum(a == b for a, b in zip(clocks, clocks[1:]))},
        "limits": "Only flags and UTC/path links checked. Finite fixes, RF completeness, index convention, "
                  "delivery before the first dwell, precision and policy performance remain unverified.",
        "by_pass": {p: {"native_samples":pass_sizes[p], "challenge_targets":count[p],
                        "flag_eligible_targets":len(leads[p])} for p in groups},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=clock_check.DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "scenario34_inventory.json")
    parser.add_argument("--fetch-manifest", action="store_true")
    args = parser.parse_args()
    native = args.data / "34/scenario34/scenario34_dev.csv"
    if args.fetch_manifest and not native.exists():
        native.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(MEMBER_URL, timeout=45) as response:
            contents = response.read()
        if b"unit1_radar" not in contents.splitlines()[0]:
            raise ValueError("Unexpected response for native manifest")
        native.write_bytes(contents)
    result = inventory(native, args.data / clock_check.CHALLENGE_NAME)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["split"], indent=2))


if __name__ == "__main__":
    main()
