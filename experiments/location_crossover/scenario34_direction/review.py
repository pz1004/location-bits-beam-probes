"""Audit the archived direction encoder, its direction-availability control, and cellwise limits."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIRECTIONS = ("increasing", "decreasing", "unknown")


def read_json(path):
    return json.loads(path.read_text())


def indexed_csv(path, key):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {int(row[key]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate target in {path}")
    return indexed


def availability_control(model):
    """Pool training hits across the two known signs, retaining the original tie and fallback."""
    cells = model["cells"]
    lookup = {}
    for segment, old_beam in enumerate(model["menu"], start=1):
        known = [c for c in cells if c["segment"] == segment and c["direction"] != "unknown"]
        hits = [sum(c["training_hits_in_menu_order"][j] for c in known) for j in range(len(model["menu"]))]
        best = max(hits)
        beam = old_beam if hits[segment - 1] == best else model["menu"][hits.index(best)]
        lookup[segment] = {"pooled_training_hits_in_menu_order": hits, "known_beam": beam,
                           "unknown_beam": old_beam}
    return lookup


def summarize(rows):
    keys = ("position", "availability", "signed", "radio")
    misses = {key: sum(r[key] for r in rows) for key in keys}
    comparisons = {}
    for new, old in (("signed", "position"), ("availability", "position"),
                     ("signed", "availability"), ("signed", "radio")):
        net = misses[new] - misses[old]
        comparisons[f"{new}_minus_{old}"] = {
            "repaired": sum(r[old] and not r[new] for r in rows),
            "introduced": sum(r[new] and not r[old] for r in rows),
            "difference_count": net,
            "difference_pp": 100 * net / len(rows),
        }
    return {"sweeps": len(rows), "misses": misses, "comparisons": comparisons}


def audit(direction_run, parent_run):
    verified = read_json(direction_run / "independent_check.json")["checked_sha256"]
    files = {"direction_freeze": direction_run / "freeze.json",
             "direction_actions": direction_run / "actions.csv",
             "direction_score": direction_run / "score/results.json",
             "old_sweep_menu_outcomes": parent_run / "gap_sweeps.csv"}
    for key, path in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != verified[key]:
            raise ValueError(f"Archived input changed: {path}")
    model = read_json(files["direction_freeze"])
    control = availability_control(model)
    menu = model["menu"]
    acts = indexed_csv(files["direction_actions"], "id")
    pass_ids = model["heldout_passes"]
    signed_cells = {(c["segment"], c["direction"]): c for c in model["cells"]}
    if len(acts) != model["test_actions"] or {int(a["pass_id"]) for a in acts.values()} != set(pass_ids):
        raise ValueError("Committed action count or test passes differ from the freeze")
    for target, action in acts.items():
        cell = signed_cells[int(action["segment"]), action["direction"]]
        if any(int(action[k]) != cell[k] for k in ("code", "old_beam", "new_beam")):
            raise ValueError(f"Committed beam choice differs from training lookup at {target}")
    mask = indexed_csv(files["old_sweep_menu_outcomes"], "target_id")
    score = indexed_csv(direction_run / "score/target_outcomes.csv", "id")
    if mask.keys() != score.keys() or not score.keys() <= acts.keys():
        raise ValueError("Cohorts differ between the archived action, outcome, and menu tables")
    rows = []
    for target, archived in score.items():
        action, m = acts[target], mask[target]
        if any(archived[k] != v for k, v in action.items()):
            raise ValueError(f"Scored row differs from committed action at {target}")
        if (m["pass_id"], m["gps_id"], m["learned_segment"], m["assigned_beam"]) != (
                action["pass_id"], action["gps_id"], action["segment"], action["old_beam"]):
            raise ValueError(f"Menu-mask metadata differs at {target}")
        hits = frozenset(map(int, m["successful_learned_beams"].split()))
        segment, direction = int(action["segment"]), action["direction"]
        signed = int(action["new_beam"]) not in hits
        position = int(action["old_beam"]) not in hits
        radio = int(m["radio_missed"])
        if (not hits.issubset(menu) or direction not in DIRECTIONS or
                int(m["no_learned_beam_succeeded"]) != (not hits) or
                int(m["wrong_choice"]) != (position and bool(hits)) or
                [int(archived[k]) for k in ("new_miss", "frozen_miss", "radio_miss", "no_menu_hit")] !=
                [signed, position, radio, not hits] or int(m["learned_missed"]) != position):
            raise ValueError(f"Menu mask and measured outcomes differ at {target}")
        control_beam = control[segment]["unknown_beam" if direction == "unknown" else "known_beam"]
        rows.append({"pass": int(action["pass_id"]), "segment": segment, "direction": direction,
                     "hits": hits, "position": position, "availability": control_beam not in hits,
                     "signed": signed, "radio": radio})
    summary = summarize(rows)
    original = read_json(files["direction_score"])["counts"]
    if (len(rows), summary["misses"]["signed"], summary["misses"]["position"], summary["misses"]["radio"]) != (
            original["scored"], original["new_misses"], original["frozen_misses"], original["radio_misses"]):
        raise ValueError("Mismatch with published direction-score counts")
    cell_bounds = []
    for segment, old_beam in enumerate(menu, start=1):
        for direction in DIRECTIONS:
            cell = [r for r in rows if r["segment"] == segment and r["direction"] == direction]
            miss_counts = [sum(beam not in r["hits"] for r in cell) for beam in menu]
            free = min(miss_counts)
            fallback = miss_counts[menu.index(old_beam)] if direction == "unknown" else free
            cell_bounds.append({"segment": segment, "direction": direction, "sweeps": len(cell),
                                "passes": sorted({r["pass"] for r in cell}),
                                "signed_minus_position_repaired": sum(r["position"] and not r["signed"] for r in cell),
                                "signed_minus_position_introduced": sum(r["signed"] and not r["position"] for r in cell),
                                "misses_in_menu_order": miss_counts, "all_cells_free": free,
                                "unknown_keeps_original": fallback,
                                "post_sweep_menu_oracle": sum(not r["hits"] for r in cell)})
    return {
        "scope": "Post-hoc, paired accounting on the archived test cohort. The availability-only control "
                 "pools the frozen training hit counts. Hindsight minima are bounds for this cohort.",
        "verified_input_sha256": verified,
        "menu": menu, "availability_control_by_segment": control, "all_passes": summary,
        "by_direction": {d: {**summarize([r for r in rows if r["direction"] == d]),
            "pass_counts": {p: sum(r["pass"] == p and r["direction"] == d for r in rows) for p in pass_ids}}
            for d in DIRECTIONS},
        "by_pass": {p: summarize([r for r in rows if r["pass"] == p]) for p in pass_ids},
        "leave_one_pass_out": {p: summarize([r for r in rows if r["pass"] != p]) for p in pass_ids},
        "hindsight_minimum_total_misses": {
            k: sum(c[k] for c in cell_bounds) for k in
            ("all_cells_free", "unknown_keeps_original", "post_sweep_menu_oracle")},
        "hindsight_by_cell": cell_bounds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results/review.json")
    args = parser.parse_args()
    result = audit(HERE / "results", HERE.parent / "scenario34_results")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
