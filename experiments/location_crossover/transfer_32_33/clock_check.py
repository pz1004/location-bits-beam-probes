"""Join the challenge's two earlier GPS slots to native UTC epochs without reading RF outcomes."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path.home() / ".cache" / "ai-beamforming" / "deepsense-transfer"
CHALLENGE_NAME = "ml_challenge_dev_radar_pos.csv"
RADAR_SLOTS = [f"unit1_radar_{i}" for i in range(1, 6)]
CHALLENGE_COLUMNS = [*RADAR_SLOTS, "unit2_loc_1", "unit2_loc_2", "unit1_pwr_60ghz"]
NATIVE_COLUMNS = [
    "index", "seq_index", "time_stamp", "unit1_radar", "unit1_pwr_60ghz",
    "unit2_loc", "unit2_interpolated_position", "unit2_mode_fix_type",
]


def projected_records(path, columns):
    """Keep only named metadata, discarding RF values and labels at the CSV boundary."""
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        indices = [header.index(column) for column in columns]
        for row in reader:
            yield {column: row[index] for column, index in zip(columns, indices)}


def utc_microseconds(value):
    stamp = datetime.strptime(value, "%H:%M:%S-%f")
    return (stamp.hour * 3600 + stamp.minute * 60 + stamp.second) * 1_000_000 + stamp.microsecond


def prior_fix(directory, row):
    if float(row["unit2_interpolated_position"]) != 0:
        return None, "interpolated"
    if row["unit2_mode_fix_type"] == "" or float(row["unit2_mode_fix_type"]) not in (2, 3):
        return None, "invalid_fix_type"
    values = [float(s) for s in (directory / row["unit2_loc"]).read_text().split()]
    if len(values) != 2:
        raise ValueError(f"Expected latitude and longitude in {row['unit2_loc']}")
    if not all(math.isfinite(v) for v in values):
        return None, "nonfinite_coordinate"
    return values, "valid"


def eligible_windows(data, scenario):
    """Return target-ID-sorted eligible row dictionaries and a JSON-serializable timing audit."""
    data = Path(data).expanduser()
    name = f"scenario{scenario}"
    directory = data / str(scenario) / name
    native = directory / f"{name}_dev.csv"
    challenge = data / CHALLENGE_NAME
    protocol = json.loads((HERE / "protocol.json").read_text())
    challenge_digest = hashlib.sha256(challenge.read_bytes()).hexdigest()
    if challenge_digest != protocol["challenge_sha256"]:
        raise ValueError("Challenge manifest differs from frozen protocol")
    native_rows = list(projected_records(native, NATIVE_COLUMNS))
    by_radar = {Path(r["unit1_radar"]): r for r in native_rows}
    for key in ("index", "unit1_radar", "unit1_pwr_60ghz", "unit2_loc"):
        if len({r[key] for r in native_rows}) != len(native_rows):
            raise ValueError(f"Duplicate native {key} in {native}")
    clocks = {r["index"]: utc_microseconds(r["time_stamp"]) for r in native_rows}
    fixes = {}
    result, target_ids = [], set()
    passes = defaultdict(Counter)
    exclusion_reasons, chosen = Counter(), Counter()
    for sample in projected_records(challenge, CHALLENGE_COLUMNS):
        target_path = Path(sample["unit1_pwr_60ghz"])
        if target_path.parts[0] != name:
            continue
        paths = [Path(sample[key]) for key in RADAR_SLOTS]
        if any(p.parts[0] != name for p in paths):
            raise ValueError(f"Mixed scenario in {target_path} window")
        slots = [by_radar[p.relative_to(name)] for p in paths]
        target = slots[-1]
        if target_path != Path(name) / target["unit1_pwr_60ghz"]:
            raise ValueError(f"Target radar and RF paths disagree in {target_path}")
        for row, key in zip(slots[:2], ("unit2_loc_1", "unit2_loc_2")):
            if Path(name) / row["unit2_loc"] != Path(sample[key]):
                raise ValueError(f"Earlier GPS and radar paths disagree in {target_path}")
        times = [clocks[row["index"]] for row in slots]
        if any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError(f"Five native UTC epochs are not strictly increasing in {target_path}")
        pass_id = int(target["seq_index"])
        if any(int(row["seq_index"]) != pass_id for row in slots):
            raise ValueError(f"Multiple passes in {target_path} window")
        target_id = int(target["index"])
        if target_id in target_ids:
            raise ValueError(f"Duplicate target {target_path}")
        target_ids.add(target_id)
        passes[pass_id]["challenge"] += 1
        rejected = []
        for slot, label in ((1, "t-3"), (0, "t-4")):
            row = slots[slot]
            gps_id = int(row["index"])
            if gps_id not in fixes:
                fixes[gps_id] = prior_fix(directory, row)
            gps, status = fixes[gps_id]
            if gps is None:
                rejected.append(status)
                continue
            result.append({
                "id": target_id, "pass_id": pass_id, "lag_us": times[-1] - times[slot],
                "gps_id": gps_id, "gps": gps, "power_path": target_path.relative_to(name).as_posix(),
            })
            passes[pass_id]["eligible"] += 1
            chosen[label] += 1
            break
        else:
            exclusion_reasons[f"t-3={rejected[0]}, t-4={rejected[1]}"] += 1
            passes[pass_id]["excluded"] += 1
    if not result:
        raise ValueError(f"No eligible windows for {name}")
    result.sort(key=lambda r: r["id"])
    lags = [r["lag_us"] for r in result]
    audit = {
        "scenario": scenario, "native_manifest_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "challenge_manifest_sha256": challenge_digest, "native_rows": len(native_rows),
        "distinct_challenge_targets": len(target_ids), "gps_eligible": len(result),
        "gps_excluded": len(target_ids) - len(result), "chosen_slot": dict(chosen),
        "gps_exclusion_reasons": dict(sorted(exclusion_reasons.items())),
        "grouped_utc_lead_us": {"min": min(lags), "median": statistics.median(lags), "max": max(lags)},
        "by_pass": {str(p): {k: c[k] for k in ("challenge", "eligible", "excluded")}
                    for p, c in sorted(passes.items())},
    }
    return result, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "clock_audit.json")
    args = parser.parse_args()
    audits = {str(n): eligible_windows(args.data, n)[1] for n in (32, 33)}
    args.output.write_text(json.dumps(audits, indent=2) + "\n")
