"""Compare coverage on the same historical eight-pass samples as the legacy methods."""

import csv
import hashlib
import json

import numpy as np

from ..run import HERE
from ..scenario34_coverage_review import simulation_summary
from . import signflip


def run():
    ref = json.loads((HERE / "pass_sensitivity/results/calibration.json").read_text())
    old = json.loads((HERE / "scenario34_coverage_review.json").read_text())[
        "historical_examples"
    ]
    for record, spec in zip(ref, old, strict=True):
        fit, target = record["fit"], record["target"]
        path = HERE / f"transfer_{fit}_{target}/results/pass_misses.csv"
        assert spec["input_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open() as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["pass_id"]))
        pop = np.array(
            [
                [
                    int(r["frames"]),
                    int(r["learned"]) - int(r["equal"]),
                    int(r["learned"]) - int(r["radio"]),
                ]
                for r in rows
            ],
            float,
        )
        truth = pop[:, 1:].sum(axis=0) / pop[:, 0].sum()
        study = pop[
            np.random.default_rng(record["seed"]).integers(len(pop), size=(10000, 8))
        ]
        exact, hull, bonf = 0, 0, 0
        flips = signflip.signs(8)
        for ndr in study:
            n, d = ndr[:, 0], ndr[:, 1:]
            scores = signflip.scores(n, d, truth, flips)
            per = scores[0]
            obs = per.max()
            exact += (scores.max(axis=1) >= obs - 1e-12).mean() > 0.05
            bonf += np.all((scores >= per - 1e-12).mean(axis=0) > 0.025)
            ci = signflip.family(n, d)
            hull += all(
                row["low"] - 1e-12 <= t <= row["high"] + 1e-12
                for row, t in zip(ci, truth, strict=True)
            )
        record["exact_joint_signflip_set"] = simulation_summary(int(exact), len(study))
        record["simultaneous_rectangle"] = simulation_summary(int(hull), len(study))
        record["marginal_signflip_bonferroni"] = simulation_summary(
            int(bonf), len(study)
        )
    return ref


if __name__ == "__main__":
    dest = HERE / "round4_inference/results/calibration.json"
    dest.write_text(json.dumps(run(), indent=2) + "\n")
    for r in json.loads(dest.read_text()):
        print(r["target"], r["exact_joint_signflip_set"], r["simultaneous_rectangle"])
