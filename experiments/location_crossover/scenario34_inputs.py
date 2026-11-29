"""Split-restricted inputs for the frozen Scenario 34 replay."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import scenario34_inventory
from .transfer_32_33 import clock_check


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "scenario34_inventory.json").read_text())
FIT_PASS_IDS = tuple(SPEC["split"]["fit"]["pass_ids"])
TEST_PASS_IDS = tuple(SPEC["split"]["test"]["pass_ids"])


def directory(data):
    return Path(data).expanduser() / "34/scenario34"


def gps_windows(data):
    """Project metadata and GPS only, including the test side; return ID-sorted targets."""
    native = directory(data) / "scenario34_dev.csv"
    challenge = Path(data) / clock_check.CHALLENGE_NAME
    # Recheck both pinned files, all path joins, pass/time order and native stride.
    current = scenario34_inventory.inventory(native, challenge)
    current["by_pass"] = {str(pid): counts for pid, counts in current["by_pass"].items()}
    if current != SPEC:
        raise ValueError("The metadata inventory differs from the planning record")
    return clock_check.eligible_windows(data, 34)


def annotate_directions(data, rows, projection):
    """Classify earlier-GPS displacement from the first three valid native fixes."""
    center = np.asarray(projection["center_lat_lon"])
    # Same WGS84 tangent-plane scale as transfer_matched.match.metres_per_degree.
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    phi = np.deg2rad(center[0])
    denom = math.sqrt(1 - e2 * math.sin(phi)**2)
    metres_per_degree = np.deg2rad([6378137 * (1 - e2) / denom**3, 6378137 * math.cos(phi) / denom])
    scaling = metres_per_degree * np.asarray(projection["axis"])
    pass_ids = {r["pass_id"] for r in rows}
    chosen_ids = {r["gps_id"] for r in rows}
    starts = defaultdict(list)
    chosen_times = {}
    base = directory(data)
    fields = ["index", "seq_index", "time_stamp", "unit2_loc",
              "unit2_interpolated_position", "unit2_mode_fix_type"]
    for row in clock_check.projected_records(base / "scenario34_dev.csv", fields):
        p, idx = int(row["seq_index"]), int(row["index"])
        if p not in pass_ids:
            continue
        t = clock_check.utc_microseconds(row["time_stamp"])
        if idx in chosen_ids:
            chosen_times[idx] = t
        if len(starts[p]) < 3:
            gps, _ = clock_check.prior_fix(base, row)
            if gps is not None:
                starts[p].append((t, (np.asarray(gps) - center) @ scaling))
    annotated = []
    for row in rows:
        first = starts[row["pass_id"]]
        direction = "unknown"
        if len(first) == 3 and first[-1][0] < chosen_times[row["gps_id"]]:
            displacement = ((np.asarray(row["gps"]) - center) @ scaling
                            - np.median([x for _, x in first]))
            if abs(displacement) > 5:
                direction = "increasing" if displacement > 0 else "decreasing"
        annotated.append(dict(row, direction=direction))
    return annotated


def _outcome_records(native_path, targets, allowed_passes):
    """Keep outcome fields behind both the pass allowlist and the exact target path join."""
    with native_path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        i_pass, i_id, i_path, i_label, i_peak = (header.index(k) for k in
            ("seq_index", "index", "unit1_pwr_60ghz", "unit1_beam", "unit1_max_pwr"))
        for fields in reader:
            p = int(fields[i_pass])
            if p not in allowed_passes:
                continue
            idx = int(fields[i_id])
            if idx not in targets:
                continue
            path = Path(fields[i_path])
            if (path.is_absolute() or ".." in path.parts or targets[idx]["pass_id"] != p
                    or path != Path(targets[idx]["power_path"])):
                raise ValueError(f"Invalid target/pass/path join at native row {idx}")
            yield {"id": idx, "pass_id": p, "power_path": path.as_posix(),
                   "label": fields[i_label], "peak": fields[i_peak]}


def audit_and_load(data, rows, side, *, freeze_sha256=None, freeze_path=None):
    """Read only allowlisted, eligible targets and check indices before releasing powers."""
    if side == "fit":
        allowed = set(FIT_PASS_IDS)
    elif side == "test":
        if not freeze_path or not freeze_sha256:
            raise ValueError("Held-out RF requires the pre-scoring commitment")
        if hashlib.sha256(Path(freeze_path).read_bytes()).hexdigest() != freeze_sha256:
            raise ValueError("Held-out RF commitment mismatch")
        allowed = set(TEST_PASS_IDS)
    else:
        raise ValueError("side must be fit or test")
    if any(r["pass_id"] not in allowed for r in rows):
        raise ValueError(f"A requested target is outside the {side} split")
    targets = {r["id"]: r for r in rows}
    if len(targets) != len(rows):
        raise ValueError("Duplicate target IDs supplied for RF audit")

    base = directory(data)
    manifest = base / "scenario34_dev.csv"
    complete = {}
    seen = set()
    reasons = Counter()
    files_sha256 = hashlib.sha256()
    tied_maxima = 0
    for record in _outcome_records(manifest, targets, allowed):
        idx = record["id"]
        if idx in seen:
            raise ValueError(f"Target {idx} occurs twice in the native manifest")
        seen.add(idx)
        raw = (base / record["power_path"]).read_bytes()
        files_sha256.update(record["power_path"].encode() + b"\0" + hashlib.sha256(raw).digest())
        values = np.array([float(token) for token in raw.split()])
        if len(values) != 64:
            raise ValueError(f"Malformed RF width for target {idx}, expected 64 slots")
        if not np.isfinite(values).all():
            reasons["nonfinite"] += 1
            continue
        if values.min() < 0:
            reasons["negative"] += 1
            continue
        peak = float(values.max())
        if peak == 0:
            reasons["zero_peak"] += 1
            continue
        label = float(record["label"])
        if not label.is_integer() or not 1 <= label <= 64 or values[int(label) - 1] != peak:
            raise ValueError(f"Native label does not select a maximum at target {idx}")
        if not math.isclose(float(record["peak"]), peak, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"Released peak disagrees at target {idx}")
        tied_maxima += int(np.count_nonzero(values == peak) > 1)
        complete[idx] = values
    if seen != targets.keys():
        raise ValueError("One or more requested RF paths could not be joined")
    retained = [r for r in rows if r["id"] in complete]
    powers = (np.stack([complete[r["id"]] for r in retained])
              if retained else np.empty((0, 64), dtype=float))
    audit = {"side": side, "allowed_pass_ids": sorted(allowed), "requested": len(rows),
             "checked_width_64": len(seen), "complete": len(retained),
             "incomplete": dict(sorted(reasons.items())), "complete_with_tied_max": tied_maxima,
             "label_slot_mismatches": 0, "released_peak_mismatches": 0,
             "native_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
             "ordered_path_and_file_sha256": files_sha256.hexdigest()}
    return retained, powers, audit
