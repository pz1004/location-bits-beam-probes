"""Apply the registered GPS history feature to development or held-out Scenario 34 passes."""

from collections import defaultdict
from functools import cache

import numpy as np

from .. import scenario34_inputs as inputs
from ..transfer_32_33 import clock_check


def add_features(data, rows, projection):
    """Add along/cross displacement from the median GPS fix aged 0.5 to 2 seconds."""
    base = inputs.directory(data)
    passes = {r["pass_id"] for r in rows}
    if not (passes.issubset(inputs.FIT_PASS_IDS) or passes.issubset(inputs.TEST_PASS_IDS)):
        raise ValueError("Request one chronological split at a time for GPS history")
    fields = ("index", "seq_index", "time_stamp", "unit2_loc",
              "unit2_interpolated_position", "unit2_mode_fix_type")
    by_id, by_pass = {}, defaultdict(list)
    for native in clock_check.projected_records(base / "scenario34_dev.csv", fields):
        pid = int(native["seq_index"])
        if pid in passes:
            idx = int(native["index"])
            time = clock_check.utc_microseconds(native["time_stamp"])
            by_id[idx] = (pid, time, native)
            by_pass[pid].append((time, idx))
    for records in by_pass.values():
        records.sort()  # At a tied time, try records in ascending native-index order.

    @cache
    def fix(idx):
        return clock_check.prior_fix(base, by_id[idx][2])[0]

    # WGS84 meridional and parallel metres per degree at the parent projection origin.
    phi = np.deg2rad(projection["center_lat_lon"][0])
    flattening = 1 / 298.257223563
    e2 = flattening * (2 - flattening)
    denom = np.sqrt(1 - e2 * np.sin(phi) ** 2)
    scale = np.deg2rad([6378137 * (1 - e2) / denom**3, 6378137 * np.cos(phi) / denom])
    along = np.asarray(projection["axis"])
    cross = np.array([-along[1], along[0]])
    result = []
    for row in rows:
        chosen = row["gps_id"]
        pid, cutoff, _ = by_id[chosen]
        target_pid, target_time, _ = by_id[row["id"]]
        if (pid != row["pass_id"] or target_pid != pid or cutoff >= target_time
                or target_time - cutoff != row["lag_us"] or not np.array_equal(fix(chosen), row["gps"])):
            raise ValueError(f"Selected fix or lead differs from parent at target {row['id']}")
        prior = {}
        for time, idx in by_pass[pid]:
            if cutoff - 2_000_000 <= time <= cutoff - 500_000 and time not in prior:
                gps = fix(idx)
                if gps is not None:
                    prior[time] = gps
        along_m = cross_m = None
        if len(prior) >= 3:
            median = np.median(list(prior.values()), axis=0)
            displacement = (np.asarray(row["gps"]) - median) * scale
            along_m, cross_m = float(displacement @ along), float(displacement @ cross)
        result.append(dict(row, n_prior_times=len(prior), along_m=along_m, cross_m=cross_m))
    return result
