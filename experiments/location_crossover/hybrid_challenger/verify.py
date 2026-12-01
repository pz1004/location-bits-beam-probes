"""Check frozen hybrid inputs, every archived decision, and paired reports without raw measurements."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..all_pairs_review import read_rows
from ..run import HERE
from . import analysis
from .replay import GUIDED, LOCAL, TRACKER, implementation_hashes
from ..radio_selection.replay import sha256


FREEZE = "b3fd451baf04bf63e156b35fc65d809d4e19f12f96532ed1f4f2965f41fd1772"
SWEEPS = "8e87796bee082bef8bfdefe718551522f090170a39febbf7edf0ab8faedc7e89"
AUDIT = "2dd6ee48e3484b20f722c5a2d171f42541c9ef63659fe1640c287d54fca494c9"


def verify(output):
    expected = {"freeze.json": FREEZE, "sweeps.csv": SWEEPS, "audit.json": AUDIT}
    for name, digest in expected.items():
        if sha256(output / name) != digest:
            raise ValueError(f"Changed hybrid archive {name}")
    fit = json.loads((output / "freeze.json").read_text())
    audit = json.loads((output / "audit.json").read_text())
    if (output / "freeze.sha256").read_text().split() != [FREEZE, "freeze.json"]:
        raise ValueError("Changed hybrid digest receipt")
    if audit["freeze_sha256"] != FREEZE or implementation_hashes() != fit["implementation_sha256"]:
        raise ValueError("Changed inputs to the frozen hybrid")
    for name, digest in audit["reconciled_sources_sha256"].items():
        if sha256(HERE / name) != digest:
            raise ValueError(f"Changed archived source: {name}")

    resets = {(r["scenario"], r["id"]): r for r in read_rows(TRACKER)}
    references = {(r["scenario"], r["id"], r["encoder"]): r for r in read_rows(GUIDED / "sweeps.csv")}
    seen = set()
    states = {}
    rows = read_rows(output / "sweeps.csv")
    for row in rows:
        sc, target, method = key = (row["scenario"], row["id"], row["encoder"])
        guide = references[key]
        reset = resets[sc, target]
        if (key in seen or row["pass_id"] != guide["pass_id"] or row["pass_id"] != reset["pass_id"]
                or row["reset_reason"] != reset["reset_reason"]):
            raise ValueError(f"Changed pass, restart or duplicate sweep {key}")
        seen.add(key)
        rule = fit["scenarios"][sc]
        model = rule["models"][method]
        rank = model["priorities_by_segment"][int(row["segment"]) - 1]
        if (rank != [int(guide["first"]), int(guide["second"])]
                or rank != [int(row["priority_1"]), int(row["priority_2"])]
                or any(row[h] != guide[g] for h, g in (
                    ("peak_power", "peak_power"), ("selected_1", "selected_1"), ("selected_2", "selected_2"),
                    ("selected_power", "selected_radio_power"), ("selected_miss", "selected_radio_miss")))):
            raise ValueError(f"Changed archived GPS or selected radio at {key}")
        for arm, priority in (("hybrid", rank), ("matched", model["order"])):
            state_key = sc, method, arm
            if row["reset_reason"]:
                pair = rule["startup_pair"]
            else:
                incumbent = states[state_key]
                pair = [incumbent, priority[1] if priority[0] == incumbent else priority[0]]
            chosen = int(row[arm + "_winner"])
            if pair != [int(row[arm + "_1"]), int(row[arm + "_2"])] or len(set(pair)) != 2 or chosen not in pair:
                raise ValueError(f"Invalid {arm} state at {key}")
            states[state_key] = chosen
    if seen != references.keys() or len(seen) != 8318:
        raise ValueError("Original cohort and hybrid targets differ")
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        analysis.reports(rows, stage)
        for path in stage.iterdir():
            if sha256(path) != sha256(output / path.name):
                raise ValueError(f"Regenerated {path.name} differs from the archive")
    return dict(sweeps_per_encoder=len(seen)//2, encoder_sweep_records=len(seen), freeze_sha256=FREEZE,
                matched_reports=["summary", "passes", "contrasts", "pass_deletions", "pooled"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=LOCAL / "results")
    print(json.dumps(verify(parser.parse_args().results), indent=2))
