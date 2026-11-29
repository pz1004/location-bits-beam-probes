"""Stage the needed GPS files from Team TII's public copy of the 2022 development data."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import threading
import time

import requests

from . import scenario34_acquire, scenario34_inventory
from .transfer_32_33 import clock_check

HERE = Path(__file__).resolve().parent
DRIVE_FOLDER = "1hTPLs6Rx1eCXO9mb-7itmJoSI2e16hhZ"
FOLDER_LIST_URL = "https://drive.google.com/embeddedfolderview?id=" + DRIVE_FOLDER
SOURCE = "https://github.com/ITU-AI-ML-in-5G-Challenge/DeepSense6G_TII/blob/main/Dataset/README.md"


def requested_paths(data):
    native = data / "34/scenario34/scenario34_dev.csv"
    challenge = data / clock_check.CHALLENGE_NAME
    inventory = json.loads((HERE / "scenario34_inventory.json").read_text())
    if (hashlib.sha256(native.read_bytes()).hexdigest() != inventory["native_sha256"]
            or hashlib.sha256(challenge.read_bytes()).hexdigest() != inventory["challenge_sha256"]):
        raise ValueError("Unexpected public release")
    rows = list(clock_check.projected_records(native, clock_check.NATIVE_COLUMNS))
    by_radar = {Path(r["unit1_radar"]): r for r in rows}
    paths = set()
    for window in clock_check.projected_records(challenge, clock_check.RADAR_SLOTS):
        for key in clock_check.RADAR_SLOTS[:2]:
            relative = Path(window[key])
            if relative.parts[0] == "scenario34":
                row = by_radar[relative.relative_to("scenario34")]
                if scenario34_inventory.flag_eligible(row):
                    paths.add(Path(row["unit2_loc"]))
    # Direction uses the first three valid native fixes of each held-out pass.
    # The full set of designated earlier slots already covers those in this release.
    starts = Counter()
    for row in rows:
        p = int(row["seq_index"])
        if p in inventory["split"]["test"]["pass_ids"] and starts[p] < 3 and scenario34_inventory.flag_eligible(row):
            paths.add(Path(row["unit2_loc"]))
            starts[p] += 1
    if any(p.parts[:2] != ("unit2", "GPS_data") or len(p.parts) != 3 for p in paths):
        raise ValueError("Unexpected position path")
    return sorted(paths)


def gps_values(raw):
    coords = tuple(float(t) for t in raw.split())
    if len(coords) != 2 or any(math.isfinite(v) and abs(v) > limit for v, limit in zip(coords, (90, 180))):
        raise ValueError("Invalid GPS coordinate file")
    return coords


def gps_members(html):
    pattern = (r'<div class="flip-entry" id="entry-([-\w]+)"[^>]*>.*?'
               r'<div class="flip-entry-title">(GPS_location_[0-9]+\.txt)</div>')
    pairs = re.findall(pattern, html, re.DOTALL)
    ids = {filename: file_id for file_id, filename in pairs}
    if len(ids) != len(pairs) or len(set(ids.values())) != len(pairs):
        raise ValueError("Duplicate GPS filenames or file identifiers")
    return ids


def native_spot_checks(data, paths):
    """Acquire a native GPS spot check in any pass absent from the reference cache."""
    base = data / "34/scenario34"
    required = set(paths)
    by_pass = defaultdict(list)
    fields = ["seq_index", "unit2_loc"]
    for row in clock_check.projected_records(base / "scenario34_dev.csv", fields):
        path = Path(row["unit2_loc"])
        if path in required:
            by_pass[int(row["seq_index"])].append(path)
    for pass_paths in by_pass.values():
        if not any((base / p).exists() for p in pass_paths):
            scenario34_acquire.acquire_member(base, pass_paths[len(pass_paths) // 2])
            time.sleep(1.5)


def fetch(data, staging, receipt, expected, workers, verify_native_by_pass):
    paths = requested_paths(data)
    listing = requests.get(FOLDER_LIST_URL, timeout=(15, 120))
    listing.raise_for_status()
    files = gps_members(listing.text)
    if any(p.name not in files for p in paths):
        raise ValueError("GPS folder is missing a requested path")
    staging.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def stage(path):
        target = staging / path.name
        if target.exists():
            gps_values(target.read_bytes())
            return
        if not hasattr(local, "session"):
            local.session = requests.Session()
        url = "https://drive.usercontent.google.com/download"
        query = {"id": files[path.name], "export": "download", "confirm": "t"}
        for attempt in range(4):
            try:
                response = local.session.get(url, params=query, timeout=(15, 60))
                if response.status_code == 429 and attempt < 3:
                    time.sleep(float(response.headers.get("Retry-After", "20")))
                    continue
                response.raise_for_status()
                gps_values(response.content)
                with tempfile.NamedTemporaryFile(dir=staging, delete=False) as tmp:
                    tmp.write(response.content)
                Path(tmp.name).replace(target)
                return
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(stage, paths), start=1):
            if i % 500 == 0:
                print(f"{i}/{len(paths)} GPS coordinates staged", flush=True)
    if verify_native_by_pass:
        native_spot_checks(data, paths)
    base = data / "34/scenario34"
    digest = hashlib.sha256()
    checks = Counter()
    for path in paths:
        raw = (staging / path.name).read_bytes()
        digest.update(path.as_posix().encode() + b"\0" + hashlib.sha256(raw).digest())
        target = base / path
        if target.exists():
            before = target.read_bytes()
            if before == raw:
                checks["byte_identical"] += 1
            elif gps_values(before) == gps_values(raw):
                checks["same_coordinates_different_bytes"] += 1
            else:
                raise ValueError(f"Existing coordinates disagree at {path}")
    if expected and digest.hexdigest() != expected:
        raise ValueError("GPS aggregate differs from the expected receipt")
    for path in paths:
        target = base / path
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                tmp.write((staging / path.name).read_bytes())
            Path(tmp.name).replace(target)
    report = {"source": SOURCE, "folder_listing": FOLDER_LIST_URL, "folder_entries": len(files),
              "required_and_fetched": len(paths), "compared_with_existing_cache": dict(checks),
              "ordered_path_and_content_sha256": digest.hexdigest()}
    receipt.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=clock_check.DEFAULT_DATA)
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--verify-native-by-pass", action="store_true",
                        help="Fetch a primary-source GPS file in each pass without an existing GPS reference")
    args = parser.parse_args()
    fetch(args.data, args.staging, args.receipt, args.expected_sha256, args.workers, args.verify_native_by_pass)
