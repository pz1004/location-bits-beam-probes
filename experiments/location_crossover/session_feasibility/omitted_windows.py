"""Check native stride-two GPS availability on the 131 omitted Scenario 34 test targets."""

import argparse
import csv
import hashlib
import io
import json
import math
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from ..transfer_32_33 import clock_check
from . import challenge_test
from .inventory import HERE, frozen, gps_only


NATIVE_IDS_SHA256 = "2499cb056c2f34e5332e4189c9516001b468c21378e89ce0bc4e7eaac2ccdcec"
HISTORY_SHA256 = "780a6f83bb1239a504708eb4a7b89b78ecb04a6b62f4b71317846067c10c371e"
GPS_PREFIX = challenge_test.ROOT + "scenario34/unit2/GPS_data/"
COUNT_FIELDS = (
    "test_windows", "native_target_rows", "same_pass_stride_two_possible",
    "preferred_coordinates_available", "fallback_coordinates_available",
    "fallback_in_segment4", "fallback_in_fine_bin2",
    "either_supplied_test_slot_in_segment4", "either_supplied_test_slot_in_fine_bin2",
)


def file_id(path):
    return int(Path(path).stem.rsplit("_", 1)[-1])


def inventory(data):
    gps_only(data)
    native = data / "34/scenario34/scenario34_dev.csv"
    native_ids = [(int(row["index"]), int(row["seq_index"]))
                  for row in clock_check.projected_records(native, ["index", "seq_index"])]
    encoded = json.dumps(native_ids, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != NATIVE_IDS_SHA256:
        raise ValueError("Native index/pass mapping changed")
    passes = {}
    for idx, pid in native_ids:
        passes.setdefault(pid, set()).add(idx)
    observed_ids = set().union(*passes.values())

    files = challenge_test.gps_and_manifest()
    manifest = files[challenge_test.MANIFEST]
    if hashlib.sha256(manifest).hexdigest() != challenge_test.MANIFEST_SHA256:
        raise ValueError("Test manifest changed")
    rows = [r for r in csv.DictReader(io.StringIO(manifest.decode()))
            if r["unit1_loc"].startswith("./scenario34/")]
    gps = {}
    for name, contents in files.items():
        if name.startswith(GPS_PREFIX):
            coords = tuple(map(float, contents.split()))
            if len(coords) != 2 or not all(map(math.isfinite, coords)):
                raise ValueError(f"Invalid vehicle coordinates at {name}")
            gps[file_id(name)] = coords

    models = frozen(HERE.parent / "scenario34_results/freeze.json", challenge_test.POLICY_SHA256)["models"]
    history = frozen(HERE.parent / "scenario34_history_holdout/results/freeze.json", HISTORY_SHA256)
    projection = models["projection"]
    segment4_cut = models["learned"]["cuts"][-1]
    fine_cuts = history["fine_gps"]["cuts_road_coordinate"]
    # This also checks the native GPS IDs, five consecutive test IDs and uniqueness of each target.
    gap_check = challenge_test.gap_inventory(rows, passes, files, projection, segment4_cut)
    gaps = {pid: rec["range"] for pid, rec in gap_check["inferred_gap_passes"].items()}
    by_pass = {pid: {"counts": dict.fromkeys(COUNT_FIELDS, 0), "before_stride_two_window": [],
                     "fallback_fine_bin2_targets": []} for pid in gaps}

    def fine_bin(idx):
        """Return zero outside segment 4, otherwise the one-based fine GPS bin."""
        lat, lon = gps[idx]
        center_lat, center_lon = projection["center_lat_lon"]
        north, east = projection["axis"]
        x = (lat - center_lat) * north + (lon - center_lon) * projection["east_scale"] * east
        return 1 + bisect_right(fine_cuts, x) if x >= segment4_cut else 0

    for row in rows:
        target = file_id(row["unit1_radar_5"])
        pid, first = next((pid, lo) for pid, (lo, hi) in gaps.items() if lo <= target <= hi)
        record = by_pass[pid]
        counts = record["counts"]
        counts["test_windows"] += 1
        counts["native_target_rows"] += int(target in observed_ids)
        supplied_bins = [fine_bin(file_id(row[key])) for key in challenge_test.GPS_SLOTS]
        counts["either_supplied_test_slot_in_segment4"] += int(any(supplied_bins))
        counts["either_supplied_test_slot_in_fine_bin2"] += int(2 in supplied_bins)

        preferred, fallback = target - 6, target - 8
        if fallback < first:
            record["before_stride_two_window"].append(target)
            continue
        counts["same_pass_stride_two_possible"] += 1
        if preferred in observed_ids or fallback in observed_ids:
            raise ValueError("A native GPS slot overlaps the development pass roster")
        counts["preferred_coordinates_available"] += int(preferred in gps)
        counts["fallback_coordinates_available"] += int(fallback in gps)
        if fallback in gps:
            slot_bin = fine_bin(fallback)
            counts["fallback_in_segment4"] += int(slot_bin > 0)
            if slot_bin == 2:
                counts["fallback_in_fine_bin2"] += 1
                record["fallback_fine_bin2_targets"].append(target)

    totals = Counter()
    for record in by_pass.values():
        totals.update(record["counts"])
        record["before_stride_two_window"].sort()
        record["fallback_fine_bin2_targets"].sort()
    return {
        "scope": "Public radar-position test GPS files and native development index/pass IDs only",
        "native_index_pass_projection_sha256": NATIVE_IDS_SHA256,
        "test_manifest_sha256": challenge_test.MANIFEST_SHA256,
        "test_archive_directory_sha256": challenge_test.DIRECTORY_SHA256,
        "scenario34_test_vehicle_gps_files": len(gps),
        "by_inferred_pass": by_pass, "totals": dict(totals),
        "interpretation": "Same-pass stride-two possible is an upper bound on eligible targets. "
            "The native development roster has no matched target rows. These two releases alone "
            "do not provide the preferred-slot fixes, acquisition times and validity flags needed "
            "to resolve eligibility and history/control disagreements for the remaining windows.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=clock_check.DEFAULT_DATA)
    args = parser.parse_args()
    print(json.dumps(inventory(args.data), indent=2, allow_nan=False))
