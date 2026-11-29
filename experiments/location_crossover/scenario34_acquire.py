"""Stage public Scenario 34 native members, keeping fit and held-out RF separate.

Run as python -m experiments.location_crossover.scenario34_acquire fit; stage
held-out power files with score --freeze FILE --freeze-sha256 DIGEST after the
action commitment. The native and challenge manifests must already be present.
"""
import argparse
import base64
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

from . import scenario34_inventory
from .transfer_32_33 import clock_check

HERE = Path(__file__).resolve().parent
API = "https://api.kaggle.com/v1/datasets/download/haythemkrid/deepsense6g-scenario-34/"


def paths_for_stage(data, stage):
    base = data / "34/scenario34"
    native = base / "scenario34_dev.csv"
    challenge = data / clock_check.CHALLENGE_NAME
    spec = json.loads((HERE / "scenario34_inventory.json").read_text())
    if (hashlib.sha256(native.read_bytes()).hexdigest() != spec["native_sha256"]
            or hashlib.sha256(challenge.read_bytes()).hexdigest() != spec["challenge_sha256"]):
        raise ValueError("Release manifests differ from the inventory")
    rows = list(clock_check.projected_records(native, clock_check.NATIVE_COLUMNS))
    by_radar = {Path(r["unit1_radar"]): r for r in rows}
    passes = set(spec["split"]["test" if stage == "score" else "fit"]["pass_ids"])
    powers = set()
    gps = set()
    if stage == "fit":
        # Includes native start-of-pass fixes used to determine travel direction.
        gps = {Path(r["unit2_loc"]) for r in rows if scenario34_inventory.flag_eligible(r)}
    for window in clock_check.projected_records(challenge, clock_check.CHALLENGE_COLUMNS):
        target_path = Path(window["unit1_pwr_60ghz"])
        if target_path.parts[0] != "scenario34":
            continue
        slots = [by_radar[Path(window[f"unit1_radar_{i}"]).relative_to("scenario34")] for i in (1, 2, 5)]
        target = slots[-1]
        if int(target["seq_index"]) not in passes:
            continue
        if target_path.relative_to("scenario34") != Path(target["unit1_pwr_60ghz"]):
            raise ValueError("Target path and native epoch disagree")
        if any(scenario34_inventory.flag_eligible(slot) for slot in slots[:2]):
            powers.add(Path(target["unit1_pwr_60ghz"]))
    return base, sorted(gps), sorted(powers)


def acquire_member(base, member):
    url = API + quote("scenario34_new/scenario34/" + member.as_posix(), safe="")
    while True:
        try:
            with urlopen(url, timeout=60) as response:
                payload = response.read()
                length = int(response.headers["Content-Length"])
                checksums = dict(pair.strip().split("=", 1)
                                 for line in response.headers.get_all("x-goog-hash", [])
                                 for pair in line.split(","))
            break
        except HTTPError as err:
            if err.code != 429:
                raise
            wait = int(err.headers.get("Retry-After", "300")) + 1
            print(f"Server rate limit; waiting {wait} seconds", flush=True)
            time.sleep(wait)
    digest = base64.b64encode(hashlib.md5(payload).digest()).decode()
    if not length or length != len(payload) or digest != checksums.get("md5"):
        raise ValueError(f"Archive length or Google Storage digest disagrees for {member}")
    target = base / member
    if target.exists() and target.read_bytes() != payload:
        raise ValueError(f"Cached bytes and native archive disagree for {member}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp.write(payload)
    os.replace(temp.name, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "score"))
    parser.add_argument("--data", type=Path, default=clock_check.DEFAULT_DATA)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--freeze-sha256")
    parser.add_argument("--refresh", action="store_true", help="Verify existing local bytes against the source")
    args = parser.parse_args()
    if args.phase == "score":
        if not args.freeze or hashlib.sha256(args.freeze.read_bytes()).hexdigest() != args.freeze_sha256:
            parser.error("A matching pre-scoring freeze file and commitment are required")
    base, gps, powers = paths_for_stage(args.data, args.phase)
    members = [r for r in gps + powers if args.refresh or not (base / r).exists()]
    print(f"{args.phase}: {len(gps)} GPS and {len(powers)} power paths; {len(members)} to retrieve", flush=True)
    for i, member in enumerate(members, 1):
        acquire_member(base, member)
        if i % 100 == 0:
            print(f"{i}/{len(members)}", flush=True)
        time.sleep(1.35)


if __name__ == "__main__":
    main()
