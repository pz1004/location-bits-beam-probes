"""Relate two-bit GPS miss differences to measured beam profiles on common held-out sweeps."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import permutations
from math import factorial, sqrt
from pathlib import Path

from ..all_pairs_review import read_rows
from ..recording_profiles.replay import SCENARIOS
from ..run import HERE, METHODS, write_csv


DEFAULT_INPUTS = (HERE / "recording_profiles/results/sweeps.csv", HERE / "guided_probes/results/sweeps.csv",
                  HERE / "hybrid_challenger/results/sweeps.csv")
CONTRASTS = ("one_probe_minus_fixed_radio", "gps_guided_tracker_minus_matched_tracker")
STRATA = ("at_most_3", "over_3")
MIN_RATIO = 10 ** (-3 / 10)


def indexed(path, include_encoder):
    by_key = {}
    for row in read_rows(path):
        key = tuple(int(row[field]) for field in ("scenario", "id", "pass_id"))
        if include_encoder:
            key += (row["encoder"],)
        if key in by_key:
            raise ValueError(f"Duplicate sweep {key} in {path}")
        by_key[key] = row
    return by_key


def checked_miss(row, power_field, miss_field, peak):
    power = float(row[power_field])
    miss = int(power < peak * MIN_RATIO)
    if not 0 <= power <= peak or miss != int(row[miss_field]):
        raise ValueError(f"Power and {miss_field} disagree for {row['scenario']}, {row['id']}")
    return miss


def stratify(paths):
    profiles, single, tracking = (indexed(path, i > 0) for i, path in enumerate(paths))
    expected = {(*key, encoder) for key in profiles for encoder in METHODS}
    if single.keys() != expected or tracking.keys() != expected or {k[0] for k in profiles} != set(SCENARIOS):
        raise ValueError("Scenarios, sweep IDs, pass groups or encoders differ across the three inputs")

    # Store four paired outcomes per stratum, ordered as 2 * GPS miss + comparator miss.
    paired = defaultdict(lambda: [0, 0, 0, 0])
    for key, profile in profiles.items():
        peak, median = float(profile["peak"]), float(profile["median"])
        if not 0 <= median <= peak or peak <= 0:
            raise ValueError(f"Invalid power profile at {key}")
        stratum = STRATA[0] if median >= peak * MIN_RATIO else STRATA[1]
        for encoder in METHODS:
            guide, tracker = single[*key, encoder], tracking[*key, encoder]
            if peak != float(guide["peak_power"]) or peak != float(tracker["peak_power"]):
                raise ValueError(f"Peak powers differ across inputs at {key}")
            outcomes = (
                (checked_miss(guide, "first_power", "parent_miss", peak),
                 checked_miss(guide, "fixed_power", "fixed_miss", peak)),
                (checked_miss(tracker, "hybrid_power", "hybrid_miss", peak),
                 checked_miss(tracker, "matched_power", "matched_miss", peak)),
            )
            for contrast, (gps, reference) in zip(CONTRASTS, outcomes, strict=True):
                paired[key[0], encoder, contrast, stratum][2 * gps + reference] += 1

    strata, recordings = [], []
    for scenario in SCENARIOS:
        for encoder in METHODS:
            for contrast in CONTRASTS:
                total = [0, 0, 0, 0]
                for stratum in STRATA:
                    counts = paired[scenario, encoder, contrast, stratum]
                    total = [a + b for a, b in zip(total, counts, strict=True)]
                    if stratum == STRATA[0]:
                        flat = sum(counts)
                    strata.append(dict(scenario=scenario, encoder=encoder, contrast=contrast,
                                       peak_to_median_db=stratum, **summarize_counts(counts)))
                recordings.append(dict(scenario=scenario, encoder=encoder, contrast=contrast,
                                       flat_sweeps=flat, flat_share_pct=100 * flat / sum(total),
                                       **summarize_counts(total)))
    return strata, recordings


def summarize_counts(counts):
    both_hit, repairs, new_misses, both_miss = counts
    n = sum(counts)
    return dict(sweeps=n, gps_misses=new_misses + both_miss, reference_misses=repairs + both_miss,
                gps_only_success=repairs, reference_only_success=new_misses,
                both_miss=both_miss, both_succeed=both_hit, net_saves=repairs - new_misses,
                gps_minus_reference_pp=100 * (new_misses - repairs) / n if n else "")


def centered_ranks(values):
    # Twice each midrank, centered on zero. Ordering exact integer fractions resolves
    # ties before any decimal rounding, and integer dot products count the exact tails.
    return [sum((other < v) - (other > v) for other in values) for v in values]


def permutation_correlation(rows):
    n = len(rows)
    x = centered_ranks([Fraction(r["flat_sweeps"], r["sweeps"]) for r in rows])
    y = centered_ranks([Fraction(-r["net_saves"], r["sweeps"]) for r in rows])
    observed = sum(a * b for a, b in zip(x, y, strict=True))
    scale = sqrt(sum(a*a for a in x) * sum(b*b for b in y))
    if not scale:
        raise ValueError("Spearman correlation requires a nonconstant predictor and contrast")
    extreme = sum(abs(sum(a * b for a, b in zip(x, perm, strict=True))) >= abs(observed)
                  for perm in permutations(y))
    return dict(recordings=n, spearman_rho=observed / scale, two_sided_extreme=extreme,
                permutations=factorial(n), exact_two_sided_p=extreme / factorial(n))


def associations(rows):
    result = []
    groups = {"all": SCENARIOS, "without_three_pass_s6": [s for s in SCENARIOS if s != 6],
              "same_epoch_only": [s for s in SCENARIOS if s != 34],
              "without_shared_location_s3": [s for s in SCENARIOS if s != 3],
              "without_shared_location_s4": [s for s in SCENARIOS if s != 4]}
    for group, scenarios in groups.items():
        for contrast in CONTRASTS:
            for encoder in METHODS:
                subset = [r for r in rows if r["scenario"] in scenarios
                          and r["contrast"] == contrast and r["encoder"] == encoder]
                result.append(dict(group=group, contrast=contrast, encoder=encoder,
                                   **permutation_correlation(subset)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs=3, type=Path, default=DEFAULT_INPUTS,
                        metavar=("PROFILE_SWEEPS", "GUIDED_PAIR_SWEEPS", "TRACKER_SWEEPS"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    strata, recordings = stratify(args.inputs)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "strata.csv", strata)
    write_csv(args.output / "recordings.csv", recordings)
    write_csv(args.output / "correlations.csv", associations(recordings))


if __name__ == "__main__":
    main()
