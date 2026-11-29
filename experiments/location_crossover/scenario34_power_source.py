"""Extract split-allowlisted native-equivalent power vectors from the public challenge CSV."""
import argparse
import csv
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

from .scenario34_acquire import acquire_member, paths_for_stage
from .transfer_32_33 import clock_check

URL = "https://api.kaggle.com/v1/datasets/download/shaimaahassanen/bf-radar/all_data_wPWR.csv"
SHA256 = "24048fd900fb5fe150289282da01658adf5870588ed11fdf884b5bdcd4a0b23e"


def extract(data, archive, phase):
    base, _, allowed = paths_for_stage(data, phase)
    allowed = set(allowed)
    if hashlib.sha256(archive).hexdigest() != SHA256:
        raise ValueError("Different aggregate release")
    fields = clock_check.CHALLENGE_COLUMNS
    mapping = {}
    for row in clock_check.projected_records(data / clock_check.CHALLENGE_NAME, fields):
        key = Path(row["unit1_pwr_60ghz"])
        if key.parts[0] == "scenario34":
            mapping[key] = tuple(Path(row[k]) for k in fields)
    stream = io.BytesIO(archive)
    columns = stream.readline().decode().strip().split(",")
    if columns[-1] != "pwr_vec" or columns[-2] != "unit1_beam":
        raise ValueError("Unexpected release schema")
    path_indices = [columns.index(k) for k in fields]
    path_col = columns.index("unit1_pwr_60ghz")
    if path_col + 1 != columns.index("unit1_beam"):
        raise ValueError("Unexpected column ordering")
    all_seen, written = set(), set()
    overlap = 0
    aggregate = hashlib.sha256()
    for line in stream:
        # Only decode paths. The released label and RF payload stay opaque
        # until the native target is located, authorized, and path-checked.
        prefix = line.split(b",", path_col + 1)
        key = Path(prefix[path_col].decode())
        if key.parts[0] != "scenario34":
            continue
        rel = key.relative_to("scenario34")
        if key in all_seen or tuple(Path(prefix[i].decode()) for i in path_indices) != mapping[key]:
            raise ValueError("Aggregate window and challenge file paths disagree")
        all_seen.add(key)
        if rel not in allowed:
            continue
        _, _, vector = prefix[-1].partition(b",")
        vector = vector.strip()
        if not vector.startswith(b'"[') or not vector.endswith(b']"'):
            raise ValueError(f"Malformed power field at {key}")
        values = [float(v) for v in vector[2:-2].split(b",")]
        if len(values) != 64:
            raise ValueError(f"Unexpected power width at {key}")
        native = "".join(f"{value:.18e}\n" for value in values).encode()
        target = base / rel
        if target.is_file():
            if target.read_bytes() != native:
                raise ValueError(f"Native file differs at {key}")
            overlap += 1
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                temp.write(native)
            Path(temp.name).replace(target)
        written.add(rel)
        aggregate.update(str(rel).encode() + b"\0" + hashlib.sha256(native).digest())
    if written != allowed or all_seen != set(mapping):
        raise ValueError("Missing or extra aggregate targets")
    return {"stage": phase, "sha256_uncompressed_csv": SHA256, "source": URL,
            "same_window_path_joins": len(all_seen), "power_files_in_allowlist": len(allowed),
            "already_present_and_byte_identical": overlap,
            "aggregate_path_and_native_file_hash_sha256": aggregate.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit","score"))
    parser.add_argument("--data", type=Path, default=clock_check.DEFAULT_DATA)
    parser.add_argument("--csv", type=Path, help="Optional unopened aggregate as opaque transport")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--freeze-sha256")
    parser.add_argument("--native-pass-check", action="store_true",
                        help="Verify the earliest committed held-out target in each pass against its native member")
    args = parser.parse_args()
    if args.phase == "score" and (not args.freeze or hashlib.sha256(args.freeze.read_bytes()).hexdigest() != args.freeze_sha256):
        parser.error("A matching pre-scoring freeze file and commitment are required")
    if args.native_pass_check and args.phase != "score":
        parser.error("The native pass check applies to held-out data after the freeze")
    if args.csv:
        raw = args.csv.read_bytes()
    else:
        with urlopen(URL, timeout=90) as stream:
            raw = stream.read()
        # Kaggle can deliver the individual large CSV as a one-member ZIP.
        if zipfile.is_zipfile(io.BytesIO(raw)):
            with zipfile.ZipFile(io.BytesIO(raw)) as bundle:
                if bundle.namelist() != ["all_data_wPWR.csv"]:
                    raise ValueError("Unexpected individual-member wrapper")
                raw = bundle.read("all_data_wPWR.csv")
    receipt = extract(args.data, raw, args.phase)
    if args.native_pass_check:
        actions = args.freeze.parent / "actions.csv"
        freeze = json.loads(args.freeze.read_text())
        if hashlib.sha256(actions.read_bytes()).hexdigest() != freeze["action_sha256"]:
            raise ValueError("Frozen actions do not match their commitment")
        first = {}
        with actions.open(newline="") as stream:
            for row in sorted(csv.DictReader(stream), key=lambda r: int(r["id"])):
                first.setdefault(int(row["pass_id"]), row)
        if set(first) != set(range(28, 36)):
            raise ValueError("Expected the eight held-out passes")
        base, _, permitted = paths_for_stage(args.data, "score")
        permitted = set(permitted)
        checks = []
        for pid, row in sorted(first.items()):
            member = Path(row["power_path"])
            if member not in permitted:
                raise ValueError("Native comparison outside the score allowlist")
            acquire_member(base, member)
            checks.append({"pass_id": pid, "target_id": int(row["id"]), "path": member.as_posix(),
                           "sha256": hashlib.sha256((base / member).read_bytes()).hexdigest()})
        receipt["byte_identical_to_individually_downloaded_native_member"] = checks
        receipt["freeze_sha256"] = args.freeze_sha256
    content = json.dumps(receipt, indent=2) + "\n"
    if args.receipt:
        args.receipt.write_text(content)
    print(content)


if __name__ == "__main__":
    main()
