"""Blindly verify the relationship between released beam labels and vector slots."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path.home() / ".cache" / "ai-beamforming" / "deepsense-transfer"


def audit(scenario_dir):
    manifest = scenario_dir / f"{scenario_dir.name}_dev.csv"
    counts = dict.fromkeys(
        (
            "rows",
            "vectors_with_64_slots",
            "wrong_width",
            "complete",
            "incomplete",
            "invalid_labels_on_complete",
            "label_to_slot_mismatches_on_complete",
            "released_peak_mismatches_on_complete",
        ),
        0,
    )
    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            counts["rows"] += 1
            path = scenario_dir / row["unit1_pwr_60ghz"]
            values = [float(token) for token in path.read_text().split()]
            if len(values) != 64:
                counts["wrong_width"] += 1
                counts["incomplete"] += 1
                continue
            counts["vectors_with_64_slots"] += 1
            if not all(math.isfinite(x) and x >= 0 for x in values) or max(values) <= 0:
                counts["incomplete"] += 1
                continue
            peak = max(values)
            counts["complete"] += 1
            try:
                label = float(row["unit1_beam"])
            except ValueError:
                label = math.nan
            if not label.is_integer() or not 1 <= label <= 64:
                counts["invalid_labels_on_complete"] += 1
            elif values[int(label) - 1] != peak:
                counts["label_to_slot_mismatches_on_complete"] += 1
            try:
                reported = float(row["unit1_max_pwr"])
            except ValueError:
                reported = math.nan
            if not math.isclose(peak, reported, rel_tol=0, abs_tol=1e-8):
                counts["released_peak_mismatches_on_complete"] += 1

    passed = counts["complete"] > 0 and all(
        counts[key] == 0
        for key in (
            "wrong_width",
            "invalid_labels_on_complete",
            "label_to_slot_mismatches_on_complete",
            "released_peak_mismatches_on_complete",
        )
    )
    return {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        **counts,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "index_check.json")
    args = parser.parse_args()
    protocol = (HERE / "protocol.json").read_bytes()
    rules = json.loads(protocol)
    scenarios = {
        str(s): audit(args.data_root / str(s) / f"scenario{s}")
        for s in (rules["train"], rules["test"])
    }
    report = {
        "protocol_sha256": hashlib.sha256(protocol).hexdigest(),
        "scenarios": scenarios,
        "passed": all(s["passed"] for s in scenarios.values()),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
