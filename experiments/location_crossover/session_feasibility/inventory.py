"""Inventory the three College Avenue challenge recordings using metadata and earlier GPS."""

import argparse
import hashlib
import json
import math
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import median

from ..transfer_32_33 import clock_check as clock


HERE = Path(__file__).resolve().parent
GPS_FIELDS = ["index", "seq_index", "time_stamp", "unit1_loc", "unit2_loc",
              "unit2_interpolated_position", "unit2_mode_fix_type"]


def frozen(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Frozen policy has changed: {path}")
    return json.loads(raw)


def gps_only(data):
    """Permit only the two types of index and GPS text members in the measurement cache."""
    base = data.resolve()
    allowed = {base / clock.CHALLENGE_NAME}
    for n in (32, 33, 34):
        folder = base / str(n) / f"scenario{n}"
        allowed.add(folder / f"scenario{n}_dev.csv")
        allowed.add(folder / "unit1/GPS_data/gps_location.txt")
        allowed.update((folder / "unit2/GPS_data").glob("*.txt"))

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            name = args[0].decode() if isinstance(args[0], bytes) else args[0]
            path = Path(name).resolve()
            if path.is_relative_to(base) and path not in allowed:
                raise PermissionError(f"Outside the GPS and metadata inventory: {path}")
    sys.addaudithook(guard)


def metre_scale(latitude):
    e2 = (1 / 298.257223563) * (2 - 1 / 298.257223563)
    phi = math.radians(latitude)
    denom = math.sqrt(1 - e2 * math.sin(phi) ** 2)
    return (math.radians(6378137 * (1 - e2) / denom ** 3),
            math.radians(6378137 * math.cos(phi) / denom))


def scenario(data, n, projection, coarse_cuts, fine_cuts, rules):
    folder = data / str(n) / f"scenario{n}"
    native = folder / f"scenario{n}_dev.csv"
    windows, audit = clock.eligible_windows(data, n)
    records = list(clock.projected_records(native, GPS_FIELDS))
    by_id = {int(r["index"]): r for r in records}
    by_pass = defaultdict(list)
    for row in records:
        by_pass[int(row["seq_index"])].append(
            (clock.utc_microseconds(row["time_stamp"]), int(row["index"])))
    paths = {Path(r["unit1_loc"]) for r in records}
    if paths != {Path("unit1/GPS_data/gps_location.txt")}:
        raise ValueError("Expected one stationary receiver GPS file")
    station_bytes = (folder / paths.pop()).read_bytes()
    station = list(map(float, station_bytes.split()))
    center = projection["center_lat_lon"]
    axis = projection["axis"]
    north, east = metre_scale(center[0])

    def along(gps, origin):
        return (gps[0] - origin[0]) * north * axis[0] + (gps[1] - origin[1]) * east * axis[1]

    @cache
    def fix(idx):
        return clock.prior_fix(folder, by_id[idx])[0]

    starts = defaultdict(list)
    for pid, entries in by_pass.items():
        for time, idx in entries:  # In native row order, as in the frozen sign rule.
            gps = fix(idx)
            if gps is not None:
                starts[pid].append((time, along(gps, center)))
                if len(starts[pid]) == 3:
                    break
        entries.sort()  # Tie ordering for the frozen history feature.

    active_values = []
    counts = {pid: {"native_rows": len(entries), "challenge_windows": audit["by_pass"][str(pid)]["challenge"],
                    "earlier_gps_windows": 0, "unknown_segment4": 0, "unknown_fine_bin2": 0,
                    "active_bin2": 0, "history_control_disagreements": 0} for pid, entries in by_pass.items()}
    for row in windows:
        pid, gps = row["pass_id"], row["gps"]
        c = counts[pid]
        c["earlier_gps_windows"] += 1
        position = (gps[0] - center[0]) * axis[0] + (gps[1] - center[1]) * projection["east_scale"] * axis[1]
        if bisect_right(coarse_cuts, position) != 3:
            continue
        cutoff = clock.utc_microseconds(by_id[row["gps_id"]]["time_stamp"])
        first = starts[pid]
        known = (len(first) == 3 and first[-1][0] < cutoff and
                 abs(along(gps, center) - median(x for _, x in first)) > 5)
        if known:
            continue
        c["unknown_segment4"] += 1
        bin_index = bisect_right(fine_cuts, position)
        if bin_index != 1:
            continue  # Both frozen policies use the same fine command in every other bin.
        c["unknown_fine_bin2"] += 1
        entries = by_pass[pid]
        start = bisect_left(entries, (cutoff - 2_000_000,))
        stop = bisect_right(entries, (cutoff - 500_000, math.inf))
        prior = {}
        for time, idx in entries[start:stop]:
            if time not in prior and (value := fix(idx)) is not None:
                prior[time] = value
        if len(prior) < 3:
            continue  # Both use the original fine command when history is unavailable.
        c["active_bin2"] += 1
        displacement = along(gps, [median(coords) for coords in zip(*prior.values())])
        split = rules[1]["split"]
        command = split["lower"] if displacement < split["threshold_m"] else split["upper"]
        c["history_control_disagreements"] += int(command != 40)
        active_values.append(displacement)

    totals = sum((Counter(c) for c in counts.values()), Counter())
    return {"station_lat_lon": station, "station_file_sha256": hashlib.sha256(station_bytes).hexdigest(),
            "native_manifest_sha256": audit["native_manifest_sha256"],
            "challenge_manifest_sha256": audit["challenge_manifest_sha256"],
            "utc_first_last": [r["time_stamp"] for r in (records[0], records[-1])],
            "passes": len(counts), "passes_with_unknown_segment4": sum(c["unknown_segment4"] > 0 for c in counts.values()),
            "passes_with_active_bin2": sum(c["active_bin2"] > 0 for c in counts.values()),
            "passes_with_disagreements": sum(c["history_control_disagreements"] > 0 for c in counts.values()),
            "totals": {key: totals[key] for key in next(iter(counts.values()))},
            "active_along_m_min_max": [min(active_values), max(active_values)] if active_values else [],
            "by_pass": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=clock.DEFAULT_DATA)
    args = parser.parse_args()
    gps_only(args.data)
    parent = frozen(HERE.parent / "scenario34_results/freeze.json",
                    "dc9a9983a8150ee899995679c56a53dd5c0ef604f75d4c085ef143a12c44ab08")
    model = parent["models"]
    history = frozen(HERE.parent / "scenario34_history_holdout/results/freeze.json",
                     "780a6f83bb1239a504708eb4a7b89b78ecb04a6b62f4b71317846067c10c371e")
    rules = history["history_rules"]
    if (len(rules) != 4 or rules[1]["split"]["feature"] != "along_m" or
            any(r["availability"] != r["frozen"] or r["split"] is not None for r in (rules[0], *rules[2:]))):
        raise ValueError("The frozen comparison must differ only in active fine bin 2")
    result = {n: scenario(args.data, n, model["projection"], model["learned"]["cuts"],
                          history["fine_gps"]["cuts_road_coordinate"], rules) for n in (32, 33, 34)}
    ref = result[34]["station_lat_lon"]
    scale = metre_scale(ref[0])
    for r in result.values():
        r["station_distance_from_34_m"] = math.hypot(
            *((a - b) * s for a, b, s in zip(r["station_lat_lon"], ref, scale, strict=True)))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
