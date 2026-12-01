"""Replay few-pass inference and model-based recording sensitivity from archived pass totals."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..all_pairs_review import read_rows
from ..run import HERE, METHODS
from ..scenario34_coverage_review import eight_pass_distribution, exact_eight_pass_hits, simulation_summary
from .statistics import paired_ratio, random_effects, t_critical


RESULTS = Path(__file__).resolve().parent / 'results'


def values(rows, key):
    return np.array([int(r[key]) for r in rows], dtype=np.int64)


def interval(scenario, analysis, comparison, encoder, bits, sizes, differences,
             family, recordings, identical=False):
    estimate, se = paired_ratio(sizes, differences)
    low, high = -100.0, 100.0
    if identical:
        if np.any(differences):
            raise ValueError('Unexpected differences for identical policies')
        low = high = 0.0
    elif len(sizes) >= 8:
        critical = t_critical(len(sizes) - 1, 0.05 / (2 * family * recordings))
        low, high = max(-100.0, estimate - critical * se), min(100.0, estimate + critical * se)
    return dict(scenario=scenario, analysis=analysis, comparison=comparison, encoder=encoder,
                bits=bits, passes=len(sizes), sweeps=int(sizes.sum()), delta=int(differences.sum()),
                family=family, recording_adjustment=recordings, estimate_pp=estimate,
                se_pp=se, low_pp=low, high_pp=high)


def primary_and_budgets():
    rows = []
    primary = read_rows(HERE / 'results/pass_misses.csv')
    selected = read_rows(HERE / 'budget_radio/results/passes.csv')
    for scenario in range(2, 9):
        p = [r for r in primary if int(r['scenario']) == scenario]
        q = [r for r in selected if int(r['scenario']) == scenario]
        if [r['pass_id'] for r in p] != [r['pass_id'] for r in q]:
            raise ValueError('Different fixed and selected pass cohorts')
        sizes = values(p, 'frames')
        if not np.array_equal(sizes, values(q, 'sweeps')):
            raise ValueError('Different fixed and selected pass sizes')
        for bits in range(5):
            equal = values(p, f'equal_frequency_{bits}')
            learned = values(p, f'learned_{bits}')
            for recordings in (1, 7):
                for encoder, counts in zip(METHODS, (equal, learned), strict=True):
                    if not np.array_equal(counts, values(q, f'{encoder}_{bits}')):
                        raise ValueError('Inconsistent GPS misses')
                    for comparison, reference, family in [('fixed', values(p, 'radio'), 15),
                                                          ('selected', values(q, 'selected_radio'), 9)]:
                        rows.append(interval(scenario, 'budget_one_probe', comparison, encoder,
                                             bits, sizes, counts-reference, family, recordings))
                rows.append(interval(scenario, 'budget_one_probe', 'equal_frequency', 'learned',
                                     bits, sizes, learned-equal, 15, recordings, identical=bits == 0))
    blind = read_rows(HERE / 'scenario34_results/score/pass_misses.csv')
    for comparison, key in (('fixed', 'radio'), ('equal_frequency', 'equal')):
        rows.append(interval(34, 'blind_one_probe', comparison, 'learned', 2, values(blind, 'scored'),
                             values(blind, 'learned')-values(blind, key), 2, 1))
    return rows


def two_bit_families():
    guided = read_rows(HERE / 'guided_probes/results/passes.csv')
    hybrid = read_rows(HERE / 'hybrid_challenger/results/passes.csv')
    intervals = []
    for scenario in [*range(2, 9), 34]:
        for encoder in METHODS:
            g = [r for r in guided if int(r['scenario']) == scenario and r['encoder'] == encoder]
            h = [r for r in hybrid if int(r['scenario']) == scenario and r['encoder'] == encoder and r['phase'] == 'all']
            if [r['pass_id'] for r in g] != [r['pass_id'] for r in h]:
                raise ValueError('Different guided and hybrid pass cohorts')
            sizes = values(g, 'sweeps')
            if not np.array_equal(sizes, values(h, 'sweeps')) or not np.array_equal(values(g, 'selected_radio_miss'), values(h, 'selected_misses')):
                raise ValueError('Different paired reference outcomes')
            contrasts = [('one_probe', 'selected', g, 'parent_miss', 'selected_radio_miss'),
                         ('guided_pair', 'selected', g, 'guided_miss', 'selected_radio_miss'),
                         ('guided_pair', 'same_menu', g, 'guided_miss', 'same_menu_pair_miss'),
                         ('guided_tracker', 'selected', h, 'hybrid_misses', 'selected_misses'),
                         ('guided_tracker', 'matched', h, 'hybrid_misses', 'matched_misses')]
            for policy, comparison, data, a, b in contrasts:
                for adjustment in (1, 8):
                    intervals.append(interval(scenario, policy, comparison, encoder, 2, sizes,
                                              values(data, a)-values(data, b), 2, adjustment))
    return intervals


def meta_analysis(intervals):
    recorded = [r for r in intervals if r['scenario'] < 10 and r['recording_adjustment'] == 1]
    arms = sorted({(r['analysis'], r['comparison'], r['encoder']) for r in recorded})
    cohorts = dict(all=[2,3,4,5,6,7,8], without_s6=[2,3,4,5,7,8],
                   unique_coordinates_keep_s3=[2,3,5,6,7,8], unique_coordinates_keep_s4=[2,4,5,6,7,8])
    results = []
    for cohort, scenarios in cohorts.items():
        for policy, control, encoder in arms:
            rows = [r for r in recorded if r['scenario'] in scenarios and
                    (r['analysis'], r['comparison'], r['encoder']) == (policy, control, encoder)]
            if sorted(r['scenario'] for r in rows) != scenarios:
                raise ValueError('Missing recording for random-effects analysis')
            effects = np.array([r['estimate_pp'] for r in rows])
            variances = np.array([r['se_pp']**2 for r in rows])
            results.append(dict(cohort=cohort, scenarios=' '.join(map(str,scenarios)),
                                analysis=policy, comparison=control, encoder=encoder,
                                **random_effects(effects, variances)))
    return results


def coverage_calibration():
    archive = json.loads((HERE / 'scenario34_coverage_review.json').read_text())
    counts, weights = eight_pass_distribution()
    critical = t_critical(7, 0.05 / 4)
    results = []
    for example in archive['historical_examples']:
        fit, target = example['fitted_on'], example['historical_target']
        path = HERE / f'transfer_{fit}_{target}/results/pass_misses.csv'
        if hashlib.sha256(path.read_bytes()).hexdigest() != example['input_sha256']:
            raise ValueError('Transfer pass archive differs from calibration inputs')
        rows = sorted(read_rows(path), key=lambda r: int(r['pass_id']))
        population = np.column_stack([values(rows,'frames'), values(rows,'learned')-values(rows,'equal'),
                                      values(rows,'learned')-values(rows,'radio')])
        ref = example['eight_pass']
        samples = np.random.default_rng(ref['outer_seed']).integers(len(rows), size=(ref['outer_studies'], 8))
        hits = exact_eight_pass_hits(population, samples, counts, weights)
        if hits != ref['joint_hits']:
            raise ValueError('Failed to reproduce exact historical bootstrap coverage')
        truth = 100*population[:,1:].sum(axis=0)/population[:,0].sum()
        studies = population[samples]
        sizes = studies[:,:,0]
        included = np.ones(len(samples), dtype=bool)
        for j in range(2):
            estimate, se = paired_ratio(sizes, studies[:,:,j+1])
            included &= np.abs(estimate-truth[j]) <= critical*se
        results.append(dict(fit=fit, target=target, passes=len(rows), seed=ref['outer_seed'],
                            population_differences_pp=truth.tolist(), bootstrap=simulation_summary(hits, len(samples)),
                            cluster_t_bonferroni=simulation_summary(int(included.sum()),len(samples))))
    return results


def write_table(path, rows):
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.7f}' if isinstance(v, (float, np.floating)) else v for k,v in row.items()})


def replay(output):
    output.mkdir(parents=True, exist_ok=True)
    data = two_bit_families()
    write_table(output/'cluster_intervals.csv', primary_and_budgets()+data)
    write_table(output/'random_effects.csv', meta_analysis(data))
    (output/'calibration.json').write_text(json.dumps(coverage_calibration(), indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument('--output', type=Path)
    args.add_argument('--check', action='store_true', help='recompute and check archived results (default)')
    options = parser.parse_args()
    if options.output:
        replay(options.output)
        return
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        replay(root)
        for path in root.iterdir():
            if path.read_bytes() != (RESULTS/path.name).read_bytes():
                raise ValueError(f'Replay differs from archive: {path.name}')
    print('Verified paired pass t intervals, REML recording sensitivities and two eight-pass calibrations.')


if __name__ == '__main__':
    main()
