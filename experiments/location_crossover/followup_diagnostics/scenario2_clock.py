"""Compare the native Scenario 2 manifest, RF and GPS with the published position arrays."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import timedelta
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import numpy as np

from baselines.location_bits import DEFAULT_DATA, load_array
from ..run import HERE, write_csv

ROOT = PurePosixPath("Scenario2/Scenario2")
NATIVE_URL = "https://www.kaggle.com/datasets/haythemkrid/deepsense6g-scenario-02/versions/1"
MANIFEST_SHA = "7e2a5ce7f3e2c55f035abdd135de88db789cf1871f5dac4c7722289b593aa678"
ARCHIVE_SHA = "61f92eb0e3b1bcc8b2ba35737a59fdfe7ba639f63ded6a94c61e7cb32d11f5de"


def rows_and_checks(archive, position):
    raw_csv = archive.read(str(ROOT / "scenario2.csv"))
    if hashlib.sha256(raw_csv).hexdigest() != MANIFEST_SHA:
        raise ValueError("Native Scenario 2 manifest digest changed")
    native = list(csv.DictReader(io.StringIO(raw_csv.decode())))
    passes = load_array(position, 2, "seq_index")
    gps = load_array(position, 2, "unit2_loc")
    powers = load_array(position, 2, "unit1_pwr_60ghz")
    if len(native) != len(passes) or len(native) != len(gps) or len(native) != len(powers):
        raise ValueError("Position and native releases have different row counts")
    test = json.loads((HERE / "results/policies.json").read_text())["scenarios"]["2"]["test_pass_ids"]
    records, fractions = [], defaultdict(list)
    seconds_match = 0
    for i, (r, g, p) in enumerate(zip(native, gps, powers, strict=True)):
        native_id = int(r["index"])
        native_pass = int(r["seq_index"])
        gps_read = np.loadtxt(io.BytesIO(archive.read(str(ROOT / r["unit2_loc"]))))
        rf_read = np.loadtxt(io.BytesIO(archive.read(str(ROOT / r["unit1_pwr_60ghz"]))))
        if native_id != i + 1 or not np.array_equal(gps_read, g) or not np.array_equal(rf_read[::-1], p):
            raise ValueError(f"Native row {native_id} did not reproduce pinned position row {i}")
        if rf_read.argmax() + 1 != int(r["unit1_beam_index"]):
            raise ValueError(f"Native one-based beam label does not match native power file {native_id}")
        h, m, s, ms = map(int, re.fullmatch(r"\['(\d+)-(\d+)-(\d+)-(\d+)'\]", r["time_stamp[UTC]"]).groups())
        clock = int(timedelta(hours=h, minutes=m, seconds=s).total_seconds())
        fractions[native_pass, clock].append(ms)
        seconds_match += PurePosixPath(r["unit1_rgb"]).stem.endswith(f"_{h:02}_{m:02}_{s:02}")
        records.append(dict(gathered_row=i, native_index=native_id, gathered_pass=int(passes[i]),
                            native_sequence=native_pass, held_out=int(passes[i] in test),
                            capture_ms_since_midnight=clock * 1000 + ms,
                            native_direction=r["unit2_direction"], fix_type=r["unit2_fix_type"]))
    split = [r["gathered_row"] for last, r in zip(records, records[1:])
             if last["gathered_pass"] == r["gathered_pass"] and last["native_sequence"] != r["native_sequence"]]
    groups_matching_fraction = sum(v == [j * (1000 // len(v)) for j in range(len(v))] for v in fractions.values())
    audit = {
        "mirror": NATIVE_URL, "zip_sha256": ARCHIVE_SHA, "manifest_sha256": MANIFEST_SHA,
        "gathered_rows_matching_native_index_minus_one_gps_and_reversed_power": len(records),
        "native_sequences": len(set(r["native_sequence"] for r in records)),
        "gathered_passes": len(set(passes)), "native_heldout_sequences": len(set(
            r["native_sequence"] for r in records if r["held_out"])), "gathered_heldout_passes": len(test),
        "extra_native_boundaries_at_gathered_rows": split,
        "native_pass_integer_second_groups": len(fractions),
        "groups_with_multiple_rows": sum(len(v) > 1 for v in fractions.values()),
        "groups_matching_j_times_floor_1000_over_n": groups_matching_fraction,
        "whole_seconds_matching_camera_filenames": seconds_match,
        "gps_fixes": dict(Counter(r["fix_type"] for r in records)),
    }
    return records, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--native-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.native_zip.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Expected the pinned Scenario 2 Kaggle version 1 ZIP")
    with ZipFile(args.native_zip) as archive:
        records, audit = rows_and_checks(archive, args.position_data)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "scenario2_row_join.csv", records)
    (args.output / "scenario2_clock.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
