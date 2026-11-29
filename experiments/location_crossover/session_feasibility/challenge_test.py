"""Audit the public challenge test manifest and GPS files without fetching other sensors."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

from ..transfer_32_33 import clock_check
from .inventory import HERE, frozen

ARCHIVE = "https://dl.dropboxusercontent.com/s/omofqnqnm6stcck/Radar_Position_Test.zip"
ARCHIVE_SIZE = 1_546_467_162
DIRECTORY_START = 1_545_812_664
DIRECTORY_SIZE = 654_476
DIRECTORY_SHA256 = "30dde6ee20516f50f24b5d670bb8421c3e0c73f55aedc692176156378fef94aa"
MANIFEST_SHA256 = "791375dffa2c3352145376f6227ce1b4fd7a6a5ad7011a6ba4f7541798116790"
POLICY_SHA256 = "dc9a9983a8150ee899995679c56a53dd5c0ef604f75d4c085ef143a12c44ab08"
ROOT = "Radar_Position_Test/"
MANIFEST = ROOT + "ml_challenge_test_radar_pos.csv"
GPS_NAME = re.compile(r"scenario(?:31|32|33|34)/unit1/GPS_data/gps_location\.txt|"
                      r"scenario(?:32|33|34)/unit2/GPS_data/GPS_location_[0-9]+\.txt")
RADAR_SLOTS = clock_check.RADAR_SLOTS
GPS_SLOTS = ("unit2_loc_1", "unit2_loc_2")


def range_bytes(start, stop):
    """Fetch [start, stop) and reject servers that try to send the whole archive."""
    request = Request(f"{ARCHIVE}?ds_meta_only={start}-{stop - 1}", headers={
        "Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity",
    })
    with urlopen(request, timeout=45) as response:
        expected = f"bytes {start}-{stop - 1}/{ARCHIVE_SIZE}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("Archive range or file size changed")
        payload = response.read(stop - start + 1)
    if len(payload) != stop - start:
        raise ValueError("Incomplete archive range")
    return payload


def allowed_member(info):
    return info.filename == MANIFEST or GPS_NAME.fullmatch(info.filename.removeprefix(ROOT)) is not None


def gps_and_manifest():
    tail = range_bytes(DIRECTORY_START, ARCHIVE_SIZE)
    if hashlib.sha256(tail[:DIRECTORY_SIZE]).hexdigest() != DIRECTORY_SHA256:
        raise ValueError("Challenge ZIP directory differs from the audited release")
    # Use a sparse temporary file. Its holes cover the sensor members we never fetch.
    with TemporaryFile() as sparse:
        sparse.seek(DIRECTORY_START)
        sparse.write(tail)
        with ZipFile(sparse) as archive:
            if archive.start_dir != DIRECTORY_START:
                raise ValueError("Unexpected ZIP directory offset")
            members = sorted(archive.infolist(), key=lambda info: info.header_offset)
            # Adjacent allowed members share a range. End it before the next member's header.
            for allowed, group in groupby(enumerate(members), key=lambda item: allowed_member(item[1])):
                if allowed:
                    batch = list(group)
                    first = batch[0][1].header_offset
                    after = batch[-1][0] + 1
                    stop = members[after].header_offset if after < len(members) else DIRECTORY_START
                    sparse.seek(first)
                    sparse.write(range_bytes(first, stop))
            return {info.filename: archive.read(info) for info in members if allowed_member(info)}


def native_passes(data, scenario):
    native = data / str(scenario) / f"scenario{scenario}/scenario{scenario}_dev.csv"
    groups = defaultdict(set)
    for row in clock_check.projected_records(native, ("index", "seq_index")):
        groups[int(row["seq_index"])].add(int(row["index"]))
    return groups


def gap_inventory(rows, passes, files, projection, cut):
    """Match test windows to ID gaps. Infer the pass ID only when one pass number is missing."""
    gaps = {}
    for pid in range(1, max(passes)):
        if pid in passes:
            continue
        if (pid > 1 and pid - 1 not in passes) or pid + 1 not in passes:
            raise ValueError("Adjacent missing pass numbers make this gap ambiguous")
        first = max(passes[pid - 1]) + 1 if pid > 1 else 1
        gaps[pid] = first, min(passes[pid + 1]) - 1

    center = projection["center_lat_lon"]
    axis = projection["axis"]

    def in_segment4(path):
        lat, lon = map(float, files[ROOT + path.removeprefix("./")].split())
        position = ((lat - center[0]) * axis[0]
                    + (lon - center[1]) * projection["east_scale"] * axis[1])
        if not math.isfinite(position):
            raise ValueError(f"Nonfinite position at {path}")
        return position >= cut

    native_ids = set().union(*passes.values())
    seen = set()
    by_gap = defaultdict(Counter)
    for row in rows:
        radar = [int(Path(row[key]).stem.rsplit("_", 1)[-1]) for key in RADAR_SLOTS]
        gps = [int(Path(row[key]).stem.rsplit("_", 1)[-1]) for key in GPS_SLOTS]
        if gps != radar[:2] or radar != list(range(radar[0], radar[0] + 5)):
            raise ValueError("Test window stride or early GPS slot changed")
        if radar[-1] in seen:
            raise ValueError("Repeated test target")
        seen.add(radar[-1])
        matching = [pid for pid, (lo, hi) in gaps.items() if lo <= radar[0] and radar[-1] <= hi]
        if len(matching) != 1:
            raise ValueError(f"Window {radar} does not fall in a unique omitted pass range")
        first, second = (in_segment4(row[key]) for key in GPS_SLOTS)
        by_gap[matching[0]].update({
            "windows": 1, "segment4_first_slot": int(first), "segment4_second_slot": int(second),
            "segment4_either_slot": int(first or second),
        })
    return {
        "dev_passes": len(passes),
        "target_ids_also_in_development_native": len(seen & native_ids),
        "inferred_gap_passes": {pid: {"range": gaps[pid], **by_gap[pid]} for pid in sorted(gaps)},
    }


def audit(data):
    files = gps_and_manifest()
    manifest = files[MANIFEST]
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Challenge test manifest changed")
    reader = csv.DictReader(io.StringIO(manifest.decode("utf-8")))
    if set(reader.fieldnames or []) != {"index", "unit1_loc", *RADAR_SLOTS, *GPS_SLOTS}:
        raise ValueError("Unexpected column in test manifest")
    cases = list(reader)
    model = frozen(HERE.parent / "scenario34_results/freeze.json", POLICY_SHA256)["models"]

    scenarios = {}
    for scenario in (31, 32, 33, 34):
        prefix = f"./scenario{scenario}/"
        rows = [row for row in cases if row["unit1_loc"].startswith(prefix)]
        if any(not row[key].startswith(prefix) for row in rows for key in [*RADAR_SLOTS, *GPS_SLOTS]):
            raise ValueError("Inconsistent scenario IDs inside test window")
        locations = {tuple(map(float, files[ROOT + row["unit1_loc"].removeprefix("./")].split()))
                     for row in rows}
        if len(locations) != 1:
            raise ValueError(f"Expected one static receiver position for Scenario {scenario}")
        scenarios[scenario] = {"window_count": len(rows), "bs_gps": list(locations.pop())}
        if scenario != 31:
            scenarios[scenario].update(gap_inventory(
                rows, native_passes(data, scenario), files, model["projection"], model["learned"]["cuts"][-1],
            ))
    if sum(item["window_count"] for item in scenarios.values()) != len(cases):
        raise ValueError("Unassigned scenario in challenge test release")
    return {
        "public_source": ARCHIVE, "central_directory_sha256": DIRECTORY_SHA256,
        "manifest_sha256": MANIFEST_SHA256, "manifest_columns": reader.fieldnames,
        "windows_total": len(cases), "scenario_metadata": scenarios,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=clock_check.DEFAULT_DATA)
    args = parser.parse_args()
    print(json.dumps(audit(args.data), indent=2, allow_nan=False))
