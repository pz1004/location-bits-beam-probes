"""Post-hoc sensitivity to treating all seven raw-GPS scenarios as one family."""

import argparse
import csv
import json
from pathlib import Path

from .intervals import crossover, difference_bands
from .run import write_csv

HERE = Path(__file__).resolve().parent


def review():
    protocol = json.loads((HERE / "protocol.json").read_text())
    with (HERE / "results/pass_misses.csv").open() as stream:
        passes = list(csv.DictReader(stream))
    with (HERE / "results/crossovers.csv").open() as stream:
        published = {int(row["scenario"]): row for row in csv.DictReader(stream)}

    scenarios = protocol["scenarios"]
    bits = protocol["bits"]
    methods = ["equal_frequency", "learned"]
    columns = ["radio"] + [f"{method}_{b}" for method in methods for b in bits]
    joint = dict(protocol, confidence=1 - (1 - protocol["confidence"]) / len(scenarios))
    rows = []
    for scenario in scenarios:
        cohort = [row for row in passes if int(row["scenario"]) == scenario]
        sizes = [int(row["frames"]) for row in cohort]
        counts = [[int(row[col]) for col in columns] for row in cohort]
        _, _, original_upper = difference_bands(sizes, counts, protocol, scenario)
        _, _, joint_upper = difference_bands(sizes, counts, joint, scenario)
        for i, method in enumerate(methods):
            original_bits = crossover(original_upper[i], bits, protocol["margin_pp"] / 100)
            if str(original_bits) != published[scenario][f"{method}_ci_high_bits"]:
                raise ValueError(f"Original crossover changed in scenario {scenario}, {method}")
            rows.append({
                "scenario": scenario,
                "method": method,
                "test_passes": len(sizes),
                "original_demonstrated_bits": original_bits,
                "seven_scenario_demonstrated_bits": crossover(joint_upper[i], bits, joint["margin_pp"] / 100),
                "seven_scenario_smallest_upper_vs_radio_pp": 100 * min(joint_upper[i]),
            })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "familywise_review.csv")
    write_csv(parser.parse_args().output, review())
