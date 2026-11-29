"""Stress-test the proposed joint interval with historical pass tables only.

Run from the repository root with python -m experiments.location_crossover.scenario34_coverage_review.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .intervals import confidence_bands


HERE = Path(__file__).resolve().parent
EIGHT_PASS_REPLICATES = 10_000
ORIGINAL_SIZE_REPLICATES = 2_000
ORIGINAL_SIZE_INNER_DRAWS = 3_000


def eight_pass_distribution():
    """Return all eight-draw multiplicities and their ordered-sequence counts."""
    count_vectors = np.array([
        np.bincount(indices, minlength=8)
        for indices in itertools.combinations_with_replacement(range(8), 8)
    ])
    weights = np.array([
        math.factorial(8) // math.prod(math.factorial(int(k)) for k in row)
        for row in count_vectors
    ])
    if len(weights) != 6435 or weights.sum() != 8 ** 8:
        raise ValueError("Incorrect eight-pass bootstrap distribution")
    return count_vectors, weights


def exact_eight_pass_hits(population, samples, multiplicities, weights):
    """Test inclusion of both known population gaps, using exact integer comparisons."""
    population_total = population.sum(axis=0)
    hits = 0
    for start in range(0, len(samples), 50):
        studies = population[samples[start:start + 50]]
        observed = studies.sum(axis=1)
        # The columns are sweep counts, learned-minus-equal and learned-minus-radio miss counts.
        obs_n = observed[:, 0]
        bootstrap_n = multiplicities @ studies[:, :, 0].T
        bootstrap_error = np.zeros_like(bootstrap_n)
        for k in (1, 2):
            bootstrap_d = multiplicities @ studies[:, :, k].T
            numerator = abs(bootstrap_d * obs_n - observed[:, k] * bootstrap_n)
            bootstrap_error = np.maximum(bootstrap_error, numerator)
        population_error = np.max(abs(
            observed[:, 1:] * population_total[0] - obs_n[:, None] * population_total[1:]
        ), axis=1)
        # q95 >= observed error iff less than 95% of inner mass is strictly below
        # that error. Each max uses a common denominator for both comparisons.
        below_error = bootstrap_error * population_total[0] < population_error * bootstrap_n
        mass_below = weights @ below_error
        hits += np.count_nonzero(20 * mass_below < 19 * 8 ** 8)
    return int(hits)


def simulation_summary(hits, reps):
    rate = hits / reps
    z = NormalDist().inv_cdf(0.975)
    denom = 1 + z ** 2 / reps
    centre = (rate + z ** 2 / (2 * reps)) / denom
    width = z * math.sqrt(rate * (1 - rate) / reps + z ** 2 / (4 * reps ** 2)) / denom
    return {
        "outer_studies": reps, "joint_hits": hits, "joint_coverage_pct": 100 * rate,
        "monte_carlo_se_pp": 100 * math.sqrt(rate * (1 - rate) / reps),
        "wilson_95_monte_carlo_pct": [100 * (centre - width), 100 * (centre + width)],
    }


def evaluate(train, test, multiplicities, weights, protocol):
    path = HERE / f"transfer_{train}_{test}/results/pass_misses.csv"
    with path.open() as stream:
        passes = sorted(csv.DictReader(stream), key=lambda row: int(row["pass_id"]))
    population = np.array([
        [int(row["frames"]), int(row["learned"]) - int(row["equal"]),
         int(row["learned"]) - int(row["radio"])]
        for row in passes
    ], dtype=np.int64)
    truth = population[:, 1:].sum(axis=0) / population[:, 0].sum()
    seed = 20261155 + test
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(passes), size=(EIGHT_PASS_REPLICATES, 8))
    exact_hits = exact_eight_pass_hits(population, samples, multiplicities, weights)

    # Secondary check for the original pass count, where exact enumeration is large.
    rng = np.random.default_rng(seed + 100)
    original_hits = 0
    for study in range(ORIGINAL_SIZE_REPLICATES):
        sample = population[rng.integers(len(passes), size=len(passes))]
        _, low, high = confidence_bands(sample[:, 0], sample[:, 1:], protocol, 1000 * test + study)
        original_hits += int(np.all(low <= truth) and np.all(truth <= high))
    return {
        "fitted_on": train, "historical_target": test, "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "population_pass_ids": [int(row["pass_id"]) for row in passes],
        "known_joint_target_pp": {"learned_minus_equal": 100 * truth[0], "learned_minus_radio": 100 * truth[1]},
        "eight_pass": {"outer_seed": seed, **simulation_summary(exact_hits, EIGHT_PASS_REPLICATES)},
        "original_pass_count": {
            "passes_per_study": len(passes), "outer_seed": seed + 100,
            "inner_seed_first_study": protocol["bootstrap_seed_base"] + 1000 * test,
            "inner_draws_per_study": protocol["bootstrap_draws"],
            **simulation_summary(original_hits, ORIGINAL_SIZE_REPLICATES),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "scenario34_coverage_review.json")
    args = parser.parse_args()
    counts, weights = eight_pass_distribution()
    protocol = json.loads((HERE / "transfer_32_33/protocol.json").read_text())
    protocol["bootstrap_draws"] = ORIGINAL_SIZE_INNER_DRAWS
    report = {
        "design": "Each historical pass table defines a hypothetical iid population, uniform on its archived passes. "
                  "Each outer study draws passes with replacement. Simultaneous coverage means that the two "
                  "risk-difference bands both contain the known ratios of population total miss differences to sweeps.",
        "eight_pass_inner": "Exact 95th percentile of the maximum absolute centered difference across both comparisons. "
                            "All 6,435 multiplicity vectors are weighted by their ordered-draw counts out of 8^8.",
        "original_pass_count_inner": "Original max-deviation band with sampled inner draws and successive integer seeds.",
        "limits": "Simulation uncertainty quantifies repeated draws from these two empirical populations. "
                  "These are neither coverage estimates for Scenario 34 nor corrected intervals for the original recordings. "
                  "Inputs contain only previously published pass counts from Scenarios 32 and 33.",
        "historical_examples": [evaluate(train, test, counts, weights, protocol) for train, test in [(32, 33), (33, 32)]],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
