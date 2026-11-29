"""Conservative two-contrast bounds at fixed pass sizes and beam choices."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .transfer_asymmetry.analyze import forward, load_run, missed

HERE = Path(__file__).resolve().parent


def conditional_bands(actions, failures):
    """Condition on the complete cohort and actions. Assume independent RF pass outcomes.

    Within-pass outcomes can be arbitrarily dependent. The two intervals refer
    to expected failure differences at these fixed actions and pass weights.
    Failures are Boolean columns in learned, equal, radio order.
    """
    failures = np.asarray(failures)
    if not actions or failures.shape != (len(actions), 3) or failures.dtype != bool:
        raise ValueError("Expected one Boolean learned/equal/radio outcome row per action")
    n = len(actions)
    reports = {}
    for col, comparator in enumerate(("equal", "radio"), start=1):
        pass_widths = defaultdict(int)
        min_total = max_total = 0
        for action, outcomes in zip(actions, failures, strict=True):
            low, high = -1, 1
            if comparator == "equal" and action["learned"] == action["equal"]:
                low, high = 0, 0
            if comparator == "radio" and action["learned"] in (action["radio_1"], action["radio_2"]):
                low = 0
            delta = int(outcomes[0]) - int(outcomes[col])
            if not low <= delta <= high:
                raise ValueError("Observed misses contradict the committed actions")
            pass_widths[action["pass_id"]] += high - low
            min_total += low
            max_total += high
        estimate = (int(failures[:, 0].sum()) - int(failures[:, col].sum())) / n
        squared_ranges = sum((width / n) ** 2 for width in pass_widths.values())
        # Two tails for each of two comparisons, with total error at most 0.05.
        radius = math.sqrt(math.log(4 / 0.05) * squared_ranges / 2)
        reports[f"learned_minus_{comparator}"] = {
            "estimate_pp": 100 * estimate,
            "low_pp": 100 * max(min_total / n, estimate - radius),
            "high_pp": 100 * min(max_total / n, estimate + radius),
        }
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=forward.DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "pass_conditional_intervals.json")
    args = parser.parse_args()
    report = {"assumption": "Independent pass outcomes conditional on fitted policies, "
                            "complete target cohort and committed actions. Within-pass dependence unrestricted.",
              "family": "Two conditional sweep-weighted contrasts, Hoeffding with Bonferroni over four tails."}
    for train, test in ((32, 33), (33, 32)):
        _, _, powers, actions, _, saved = load_run(args.data, train, test)
        bands = conditional_bands(actions, missed(powers, actions))
        for name, band in bands.items():
            if not math.isclose(band["estimate_pp"], saved["simultaneous_95_percent"][name]["diff_pp"],
                                rel_tol=0, abs_tol=1e-10):
                raise ValueError("Conditional-band point estimate differs from frozen replay")
        report[f"{train}_to_{test}"] = bands
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
