"""Replay the post hoc one-bit Scenario 8 recoding using the archived guided sweep powers."""

import argparse
import json
from pathlib import Path

from ..all_pairs_review import read_rows


STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "guided_probes/results"


def check_recoding(results=RESULTS):
    model = json.loads((results / "freeze.json").read_text())["scenarios"]["8"]["models"]["equal_frequency"]
    segment_pairs = [tuple(sorted((row["primary"], row["challenger"]))) for row in model["segments"]]
    if len(segment_pairs) != 4 or segment_pairs[0] != segment_pairs[1] or segment_pairs[2] != segment_pairs[3]:
        raise ValueError("Merging adjacent equal-frequency segments did not preserve the commanded pairs")
    decoder = [segment_pairs[0], segment_pairs[2]]
    if decoder[0] == decoder[1]:
        raise ValueError("Both recoded messages sent the same pair")

    policies = json.loads((STUDY / "results/policies.json").read_text())["scenarios"]["8"]["equal_frequency"]
    rule, = (rule for rule in policies if rule["bits"] == 2)
    if rule["beams_zero_based"] != model["menu"] or len(rule["cuts"]) != 3:
        raise ValueError("The original segment map and guided freeze disagree")

    rows = [row for row in read_rows(results / "sweeps.csv")
            if row["scenario"] == "8" and row["encoder"] == "equal_frequency"]
    targets = set()
    passes = set()
    misses = 0
    for row in rows:
        segment = int(row["segment"])
        target = int(row["id"])
        if target in targets or not 1 <= segment <= 4:
            raise ValueError(f"Duplicate target or invalid segment at {target}")
        targets.add(target)
        passes.add(int(row["pass_id"]))
        bit = int(segment > 2)
        powers = {int(row["first"]): float(row["first_power"]), int(row["second"]): float(row["second_power"])}
        if set(decoder[bit]) != powers.keys():
            raise ValueError(f"The recoding changed the commanded pair at target {target}")
        power = max(powers[beam] for beam in decoder[bit])
        miss = int(power < float(row["peak_power"]) * 10 ** (-3 / 10))
        if power != float(row["guided_power"]) or miss != int(row["guided_miss"]):
            raise ValueError(f"The recoding changed the measured power or miss flag at target {target}")
        misses += miss

    reference, = (r for r in read_rows(STUDY / "all_pairs_review.csv") if r["scenario"] == "8")
    if (len(targets), len(passes), int(reference["pairs_evaluated"])) != (
            int(reference["sweeps"]), int(reference["passes"]), 2016):
        raise ValueError("The scored cohort differs from the Scenario 8 fixed-pair enumeration")
    best = int(reference["min_pair_misses"])
    return {"scenario": 8, "encoder": "equal_frequency", "analysis": "post hoc", "bits": 1, "probes": 2,
            "middle_cut": rule["cuts"][1], "pair_below_cut": list(decoder[0]), "pair_at_or_above_cut": list(decoder[1]),
            "passes": len(passes), "sweeps": len(targets), "identical_stronger_powers": len(targets),
            "identical_miss_flags": len(targets), "recoded_misses": misses,
            "best_fixed_pair_misses": best, "fewer_misses_than_best_fixed_pair": best - misses}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="Guided replay results directory")
    args = parser.parse_args()
    print(json.dumps(check_recoding(args.results), indent=2))
