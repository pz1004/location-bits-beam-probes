"""Reproduce the two retrospective Scenario 34 checks and the original blind counts."""

import argparse
import json
from pathlib import Path

from ..scenario34_finer.unknown_gap import indexed_rows
from ..transfer_32_33 import replay
from .review_control import verify_control
from .review_stability import verify_stability
from .run import PARENT


def blind_counts():
    check = json.loads((PARENT / "independent_check.json").read_text())
    for path, expected in check["input_sha256"].items():
        if replay.digest(PARENT / path) != expected:
            raise ValueError(f"Original blind replay input changed: {path}")

    actions = indexed_rows(PARENT / "actions.csv")
    outcomes = indexed_rows(PARENT / "score/target_outcomes.csv")
    misses = {"learned": 0, "equal": 0, "radio": 0}
    minimum_ratio = 10 ** (-replay.PROTOCOL["failure_threshold_db"] / 10)
    for target, row in outcomes.items():
        if any(row[key] != value for key, value in actions[target].items()):
            raise ValueError(f"Blind sweep {target} differs from its committed action")
        minimum_power = float(row["oracle_power"]) * minimum_ratio
        for policy in misses:
            missed = int(float(row[f"{policy}_power"]) < minimum_power)
            if missed != int(row[f"{policy}_missed"]):
                raise ValueError(f"Blind sweep {target} differs from its archived {policy} score")
            misses[policy] += missed
    if (len(outcomes) != check["scored_targets"] or
            [misses["learned"], misses["equal"], misses["radio"]] != check["verified_misses"]):
        raise ValueError("Reconstructed blind miss counts differ from the independent check")
    return {
        "freeze_sha256": replay.digest(PARENT / "freeze.json"),
        "actions_sha256": check["input_sha256"]["actions.csv"],
        "committed_actions": len(actions),
        "scored_sweeps": len(outcomes),
        "contributing_passes": len({r["pass_id"] for r in outcomes.values()}),
        "misses": misses,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=replay.DEFAULT_DATA,
                        help="Root of the populated DeepSense transfer cache")
    parser.add_argument("--output", type=Path, help="Write JSON to a new file (default: stdout)")
    args = parser.parse_args()

    # The deletion analysis uses training RF and held-out commands only.
    stability = verify_stability(args.data)
    result = {
        "original_blind_comparison": blind_counts(),
        "post_hoc_beam_40_control": verify_control(),
        "training_pass_deletion": stability,
    }
    if args.output is None:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        replay.store_json(args.output, result)


if __name__ == "__main__":
    main()
