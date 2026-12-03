"""Replay an adjacent-index RF tracker and decompose the GPS tracking comparison."""

import argparse
import hashlib
import json
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from baselines.location_bits import DEFAULT_DATA
from ..acquisition_tracking.cohorts import load_cohort
from ..acquisition_tracking.replay import TRANSFER_DATA
from ..acquisition_tracking.tracker import score_tracker, verify_tracker
from ..reproduce import compare_files, require_equal
from ..round4_inference.menu import SCENARIOS
from ..run import HERE, METHODS, write_csv
from ..verify_archive import read_rows

LOCAL = Path(__file__).resolve().parent
ARCHIVE = LOCAL / "results"
COUNTS = ("sweeps", "adjacent", "selected_rf", "zero_bit_menu", "guided_tracker",
          "guided_pair", "one_probe", "fixed")


def trace_rows(position, native):
    spec = json.loads((LOCAL / "protocol.json").read_text())
    source = (HERE / spec["startup_source"]).read_bytes()
    require_equal(hashlib.sha256(source).hexdigest(), spec["startup_source_sha256"], "startup rules")
    parents = json.loads(source)
    ranks = []
    for i in range(spec["indices"]):
        neighbors = [i + offset for offset in spec["neighbor_offset_order"] if 0 <= i + offset < spec["indices"]]
        ranks.append(neighbors if len(neighbors) == 2 else neighbors * 2)
    sweeps, checks = [], []
    for sc in SCENARIOS:
        cohort = load_cohort(sc, "test", position, native)
        parent = parents[str(sc)]
        require_equal(parent["startup_pair"], list(cohort.pair), "original startup pair")
        policy = dict(startup_pair=parent["startup_pair"], gap_threshold_us=parent["gap_threshold_us"],
                      depth=2, challengers=ranks)
        args = (policy, cohort.power, cohort.ids, cohort.passes)
        clock = dict(times_us=cohort.times_us, tied=cohort.tied)
        trace = score_tracker(*args, **clock)
        checks.append(dict(scenario=sc, **verify_tracker(*args, **clock)))
        for i, sweep in enumerate(cohort.ids):
            sweeps.append(dict(scenario=sc, id=int(sweep), pass_id=int(cohort.passes[i]),
                               reset_reason=trace["reset_reason"][i], first=int(trace["first"][i]),
                               second=int(trace["second"][i]), winner=int(trace["chosen"][i]),
                               retained_power=float(trace["selected_power"][i]),
                               miss=int(trace["missed"][i])))
    return sweeps, checks


def key(row):
    return int(row["scenario"]), int(row["pass_id"]), int(row["id"]), row["encoder"]


def indexed(file):
    rows = read_rows(HERE / file)
    index = {key(r): r for r in rows}
    require_equal(len(index), len(rows), file)
    return index


def sign_tally(savings):
    return dict(wins=sum(v > 0 for v in savings), ties=sum(v == 0 for v in savings),
                losses=sum(v < 0 for v in savings))


def exact_sign_test(savings):
    tally = sign_tally(savings)
    n = tally["wins"] + tally["losses"]
    lower_count = min(tally["wins"], tally["losses"])
    two_tails = 2 * sum(comb(n, k) for k in range(lower_count + 1))
    return dict(**tally, two_sided_exact_p=min(1.0, two_tails / 2**n))


def summarize(sweeps):
    menu = indexed("round4_inference/results/menu_sweeps.csv")
    stateless = indexed("guided_probes/results/sweeps.csv")
    hybrid = indexed("hybrid_challenger/results/sweeps.csv")
    by_pass = defaultdict(lambda: defaultdict(int))
    seen = set()
    for row in sweeps:
        sc, pid, sweep = (int(row[k]) for k in ("scenario", "pass_id", "id"))
        for method in METHODS:
            lookup = sc, pid, sweep, method
            if lookup in seen:
                raise ValueError(f"Duplicate adjacent sweep {lookup}")
            seen.add(lookup)
            m, s, h = menu[lookup], stateless[lookup], hybrid[lookup]
            require_equal(m["rf"], s["selected_radio_miss"], "common RF outcome")
            require_equal(m["hybrid"], h["hybrid_miss"], "common guided tracker outcome")
            require_equal(row["reset_reason"], h["reset_reason"], "common reset schedule")
            block = by_pass[sc, pid, method]
            block["sweeps"] += 1
            block["adjacent"] += int(row["miss"])
            block["selected_rf"] += int(m["rf"])
            block["zero_bit_menu"] += int(m["miss"])
            block["guided_tracker"] += int(m["hybrid"])
            block["guided_pair"] += int(s["guided_miss"])
            block["one_probe"] += int(s["parent_miss"])
            block["fixed"] += int(s["fixed_miss"])
    for index in (menu, stateless, hybrid):
        require_equal(seen, set(index), "paired sweep identities")
    passes = [dict(scenario=sc, pass_id=pid, encoder=enc, **v)
              for (sc, pid, enc), v in sorted(by_pass.items())]
    by_recording = []
    changes = {"rf_to_menu": ("selected_rf", "zero_bit_menu"),
               "menu_to_guided_tracker": ("zero_bit_menu", "guided_tracker"),
               "rf_to_guided_tracker": ("selected_rf", "guided_tracker"),
               "guided_pair_to_guided_tracker": ("guided_pair", "guided_tracker"),
               "adjacent_to_guided_tracker": ("adjacent", "guided_tracker")}
    pooled = {}
    tests = {}
    for enc in METHODS:
        totals = []
        for sc in SCENARIOS:
            group = [r for r in passes if (r["scenario"], r["encoder"]) == (sc, enc)]
            total = {k: sum(r[k] for r in group) for k in COUNTS}
            signs = sign_tally([r["zero_bit_menu"] - r["guided_tracker"] for r in group])
            by_recording.append(dict(scenario=sc, encoder=enc, passes=len(group), **total,
                                     menu_to_guided_tracker_pass_signs=signs))
            totals.append(total)
            if sc in (2, 34):
                tests[f"scenario_{sc}_{enc}_one_probe_vs_fixed"] = exact_sign_test(
                    [r["fixed"] - r["one_probe"] for r in group])
        pooled[enc] = {f"{label}_savings_pp": round(100 * mean((v[a] - v[b]) / v["sweeps"]
                      for v in totals), 9) for label, (a, b) in changes.items()}
        pooled[enc]["menu_to_guided_tracker_pass_signs"] = sign_tally(
            [r["zero_bit_menu"] - r["guided_tracker"] for r in passes if r["encoder"] == enc])
    return passes, dict(recordings=by_recording, equal_recording_weight=pooled, exact_sign_tests=tests)


def write_summary(output, sweeps):
    passes, summary = summarize(sweeps)
    write_csv(output / "passes.csv", passes)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--native-data", type=Path, default=TRANSFER_DATA)
    p.add_argument("--output", type=Path, help="Write raw replay files into a new directory.")
    p.add_argument("--archive-only", action="store_true", help="Recount all paired comparisons from archived sweeps.")
    args = p.parse_args()
    if args.archive_only and args.output:
        p.error("--output is only for raw replay")
    with TemporaryDirectory() as tmp:
        output = args.output or Path(tmp)
        if args.output:
            output.mkdir(parents=True, exist_ok=False)
        if args.archive_only:
            sweeps = read_rows(ARCHIVE / "sweeps.csv")
        else:
            sweeps, checks = trace_rows(args.position_data, args.native_data)
            write_csv(output / "sweeps.csv", sweeps)
            write_csv(output / "trace_checks.csv", checks)
        write_summary(output, sweeps)
        if not args.output:
            for file in output.iterdir():
                compare_files(file, ARCHIVE / file.name)
            print("Verified adjacent-index replay and paired tracker comparisons.")


if __name__ == "__main__":
    main()
