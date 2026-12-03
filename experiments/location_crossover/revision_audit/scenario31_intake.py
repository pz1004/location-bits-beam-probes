"""Count native groups and challenge-linked earlier-fix flags without reading RF columns."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from ..transfer_32_33.clock_check import projected_records, utc_microseconds, RADAR_SLOTS

NATIVE = ("index", "seq_index", "time_stamp", "unit1_radar", "unit2_loc",
          "unit2_mode_fix_type", "unit2_interpolated_position")
SOURCE = "https://api.kaggle.com/v1/datasets/download/flippedliu/deepsense6g/scenario31%2Fscenario31_dev.csv"


def inventory(native, challenge):
    with native.open(newline="") as stream:
        columns = next(csv.reader(stream))
    rows = list(projected_records(native, NATIVE))
    by_radar = {Path(row["unit1_radar"]): row for row in rows}
    order = [int(row["seq_index"]) for row in rows]
    groups = list(dict.fromkeys(order))
    assert order == sorted(order) and len(by_radar) == len(rows)
    fit_end = 3 * len(groups) // 4
    test_count = max(8, len(groups) - fit_end)
    fit, test = groups[:-test_count], groups[-test_count:]
    assert fit
    targets = Counter()
    valid = Counter()
    for sample in projected_records(challenge, [*RADAR_SLOTS, "unit2_loc_1", "unit2_loc_2"]):
        paths = [Path(sample[s]) for s in RADAR_SLOTS]
        if paths[-1].parts[0] != "scenario31":
            continue
        times = [by_radar[p.relative_to("scenario31")] for p in paths]
        pid = int(times[-1]["seq_index"])
        assert all(int(r["seq_index"]) == pid for r in times)
        ts = [utc_microseconds(r["time_stamp"]) for r in times]
        assert all(a < b for a,b in zip(ts,ts[1:]))
        targets[pid] += 1
        for i in (1, 0):
            fix = times[i]
            assert Path(sample[f"unit2_loc_{i+1}"]) == Path("scenario31") / fix["unit2_loc"]
            if fix["unit2_mode_fix_type"] and float(fix["unit2_mode_fix_type"]) in (2,3) and float(fix["unit2_interpolated_position"]) == 0:
                valid[pid] += 1
                break
    return {"native_source":SOURCE, "native_sha256":hashlib.sha256(native.read_bytes()).hexdigest(),
            "native_read_columns":list(NATIVE),"challenge_sha256":hashlib.sha256(challenge.read_bytes()).hexdigest(),
            "native_rf_storage":"external vectors referenced by unit1_pwr_60ghz" if "unit1_pwr_60ghz" in columns else "undocumented",
            "native_rows":len(rows),"native_groups":len(groups),"three_quarter_holdout_groups":len(groups)-fit_end,
            "metadata_split_fit_ids":fit,"metadata_split_holdout_ids":test,
            "split_rule":"first floor(3G/4) fit, extend the holdout to eight if needed, by metadata only",
            "by_side":{name:{"native_rows":sum(order.count(p) for p in ids),"challenge_targets":sum(targets[p] for p in ids),
                             "flag_eligible":sum(valid[p] for p in ids),"passes_with_eligible_flags":sum(valid[p]>0 for p in ids)} for name,ids in (("fit",fit),("holdout",test))},
            "scope":"IDs, paths, grouped clocks and flags only. No validity claim about the coordinate values, beam count in vectors, or RF completeness. No Scenario 31 policy was scored."}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native",type=Path)
    parser.add_argument("challenge",type=Path)
    args=parser.parse_args()
    print(json.dumps(inventory(args.native,args.challenge),indent=2))
