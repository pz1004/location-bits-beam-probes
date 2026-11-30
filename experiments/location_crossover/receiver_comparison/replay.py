"""Paired retrospective uncertainty for miss-rate and mean-loss differences."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..all_pairs_review import read_rows
from ..run import HERE, METHODS, write_csv


SWEEPS = HERE / "guided_probes/results/sweeps.csv"
# Each entry represents one distinct stationary unit1_loc in the position release.
SITES = ((2,), (3, 4), (5,), (6,), (7,), (8,))
# The encoder axis always comes last so intervals can cover both jointly.
FAMILIES = [(endpoint, probes, radio) for endpoint in ("miss_pp", "mean_loss_db")
            for probes in (1, 2) for radio in ("fixed", "selected")]


@dataclass
class Recording:
    pass_ids: np.ndarray
    sizes: np.ndarray
    totals: np.ndarray
    draw_sizes: np.ndarray
    draw_totals: np.ndarray


def tally_recording(rows):
    """Pair by target, verify released powers/flags, then sum differences within passes."""
    by_encoder = {}
    for encoder in METHODS:
        arm = [r for r in rows if r["encoder"] == encoder]
        by_encoder[encoder] = {r["id"]: r for r in arm}
        if len(arm) != len(by_encoder[encoder]):
            raise ValueError(f"Duplicate target for {encoder}")
    left, right = (by_encoder[e] for e in METHODS)
    if left.keys() != right.keys() or len(rows) != 2 * len(left):
        raise ValueError("Different target IDs or an unknown encoder")
    ids = list(left)
    common = ("pass_id", "peak_power", "fixed_1", "fixed_2", "selected_1", "selected_2",
              "fixed_power", "selected_radio_power", "fixed_miss", "selected_radio_miss")
    for target in ids:
        if any(left[target][key] != right[target][key] for key in common):
            raise ValueError(f"Radio observations or pass disagree on target {target}")
    pass_ids, groups, sizes = np.unique([int(left[t]["pass_id"]) for t in ids],
                                       return_inverse=True, return_counts=True)
    totals = np.zeros((len(pass_ids), len(FAMILIES), len(METHODS)))
    for column, encoder in enumerate(METHODS):
        arm = [by_encoder[encoder][t] for t in ids]
        powers = np.array([[float(r[k]) for k in ("peak_power", "first_power", "guided_power",
                                                  "fixed_power", "selected_radio_power")] for r in arm])
        if np.any(powers <= 0) or not np.isfinite(powers).all() or np.any(powers[:, 1:] > powers[:, :1]):
            raise ValueError("Invalid power for paired loss")
        loss = 10 * np.log10(powers[:, :1] / powers[:, 1:])
        misses = np.array([[int(r[k]) for k in ("parent_miss", "guided_miss", "fixed_miss",
                                               "selected_radio_miss")] for r in arm])
        if not np.array_equal(loss > 3.0, misses):
            raise ValueError("Scored powers disagree with the archived miss flags")
        for j, (endpoint, probes, radio) in enumerate(FAMILIES):
            radio_column = 2 if radio == "fixed" else 3
            values = 100 * misses if endpoint == "miss_pp" else loss
            np.add.at(totals[:, j, column], groups, values[:, probes - 1] - values[:, radio_column])
    return pass_ids, sizes, totals


def draw_passes(scenario, rows, protocol):
    pass_ids, sizes, totals = tally_recording(rows)
    rng = np.random.default_rng(protocol["bootstrap_seed_base"] + scenario)
    count = protocol["bootstrap_draws"]
    draw_sizes = np.empty(count, dtype=int)
    draw_totals = np.empty((count, len(FAMILIES), len(METHODS)))
    for start in range(0, count, 1024):
        batch = slice(start, min(start + 1024, count))
        indices = rng.integers(len(sizes), size=(batch.stop - start, len(sizes)))
        draw_sizes[batch] = sizes[indices].sum(axis=1)
        draw_totals[batch] = totals[indices].sum(axis=1)
    return Recording(pass_ids, sizes, totals, draw_sizes, draw_totals)


def interval_rows(point, draws, pass_weights, enough, meta):
    """Separate two-encoder bands per endpoint, probe count and radio policy."""
    radius = np.quantile(np.max(np.abs(draws - point), axis=-1), .95, axis=0, method="higher")
    # Two contrasts and two tails. A pass of normalized weight w ranges over [-100w,+100w].
    hoeffding_radius = 100 * np.sqrt(2 * np.log(4 / .05) * np.sum(pass_weights**2))
    if not np.isclose(pass_weights.sum(), 1):
        raise ValueError("Unnormalized pass weights")
    rows = []
    for i, (endpoint, probes, radio) in enumerate(FAMILIES):
        lower, upper = point[i] - radius[i], point[i] + radius[i]
        bounded_low, bounded_high = [None, None], [None, None]
        if endpoint == "miss_pp":
            lower, upper = np.clip([lower, upper], -100., 100.)
            if not enough:
                lower, upper = [-100.] * 2, [100.] * 2
            bounded_low, bounded_high = np.clip([point[i] - hoeffding_radius,
                                                 point[i] + hoeffding_radius], -100., 100.)
        elif not enough:
            lower, upper = [None, None], [None, None]
        for e, encoder in enumerate(METHODS):
            rows.append(dict(meta, endpoint=endpoint, gps_probes=probes, radio=radio,
                             encoder=encoder, difference=point[i, e], nominal_low=lower[e],
                             nominal_high=upper[e], bounded_low=bounded_low[e], bounded_high=bounded_high[e]))
    return rows


def recording_results(scenario, record, minimum_passes):
    n = record.sizes.sum()
    total = record.totals.sum(axis=0)
    meta = dict(scenario=scenario, passes=len(record.sizes), sweeps=n)
    draws = record.draw_totals / record.draw_sizes[:, None, None]
    summary = interval_rows(total / n, draws, record.sizes / n,
                            meta["passes"] >= minimum_passes, meta)
    deletions = []
    for i, (endpoint, probes, radio) in enumerate(FAMILIES):
        estimates = (total[i] - record.totals[:, i]) / (n - record.sizes)[:, None]
        for e, encoder in enumerate(METHODS):
            for p, pass_id in enumerate(record.pass_ids):
                deletions.append(dict(scenario=scenario, omitted_pass=pass_id, sweeps=n-record.sizes[p],
                                      endpoint=endpoint, gps_probes=probes, radio=radio, encoder=encoder,
                                      difference=estimates[p, e]))
    return summary, deletions


def pool(label, scenarios, records):
    members = [records[s] for s in scenarios]
    sizes = np.array([r.sizes.sum() for r in members])
    totals = np.array([r.totals.sum(axis=0) for r in members])
    n = sizes.sum()
    meta = dict(cohort=label, scenarios=" ".join(map(str, scenarios)), recordings=len(sizes),
                passes=sum(len(r.sizes) for r in members), sweeps=n)
    output = []
    for weights in ("equal_recording", "sweep"):
        if weights == "equal_recording":
            point = (totals / sizes[:, None, None]).mean(axis=0)
            draws = sum(r.draw_totals / r.draw_sizes[:, None, None] for r in members) / len(members)
            pass_weights = np.concatenate([r.sizes / r.sizes.sum() for r in members]) / len(members)
        else:
            point = totals.sum(axis=0) / n
            draws = sum(r.draw_totals for r in members) / sum(r.draw_sizes for r in members)[:, None, None]
            pass_weights = np.concatenate([r.sizes for r in members]) / n
        output.extend(interval_rows(point, draws, pass_weights, True, dict(meta, weighting=weights)))
    return output


def descriptive_counts(sweeps):
    cohorts = {
        "all_same_epoch": range(2, 9),
        "without_design_sites": range(3, 8),
        "earlier_gps": [34],
        "without_design_sites_plus_earlier_gps": [3, 4, 5, 6, 7, 34],
    }
    output = []
    for name, scenarios in cohorts.items():
        for encoder in METHODS:
            rows = [r for r in sweeps if int(r["scenario"]) in scenarios and r["encoder"] == encoder]
            keys = {(r["scenario"], r["id"]) for r in rows}
            if len(keys) != len(rows):
                raise ValueError("Duplicate target in descriptive cohort")
            one, guided, fixed, selected = (sum(int(r[k]) for r in rows) for k in
                                            ("parent_miss", "guided_miss", "fixed_miss", "selected_radio_miss"))
            output.append(dict(cohort=name, scenarios=" ".join(map(str, scenarios)), encoder=encoder,
                               sweeps=len(rows), one_probe_misses=one, guided_misses=guided,
                               fixed_radio_misses=fixed, selected_radio_misses=selected,
                               one_minus_selected_pp=100*(one-selected)/len(rows),
                               guided_minus_selected_pp=100*(guided-selected)/len(rows)))
    return output


def write_reports(output, sweeps_file=SWEEPS):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads((HERE / "protocol.json").read_text())
    same_epoch = protocol["scenarios"]
    sweeps = read_rows(sweeps_file)
    records, recording_rows, deletions = {}, [], []
    for scenario in [*same_epoch, 34]:
        source = [r for r in sweeps if int(r["scenario"]) == scenario]
        records[scenario] = draw_passes(scenario, source, protocol)
        summary, omitted = recording_results(scenario, records[scenario],
                                             protocol["minimum_test_passes_for_bootstrap"])
        recording_rows.extend(summary)
        deletions.extend(omitted)
    cohorts = {"all_same_epoch": same_epoch, "without_design_sites": [3, 4, 5, 6, 7]}
    for site in SITES:
        cohorts["omit_site_" + "_".join(map(str, site))] = [s for s in same_epoch if s not in site]
    pooled = [row for name, scenarios in cohorts.items() for row in pool(name, scenarios, records)]
    methods = {
        "status": "Retrospective. All policies and target IDs are held fixed.",
        "source": str(SWEEPS.relative_to(HERE)),
        "source_sha256": hashlib.sha256(sweeps_file.read_bytes()).hexdigest(),
        "grouping": "Released pass IDs within each recording. Scenario 34 is reported separately.",
        "estimates": "GPS minus radio, two transmitted GPS bits. Ratio of paired pass totals to sweeps within recording; pools weight recordings equally or each sweep equally.",
        "bootstrap": f"{protocol['bootstrap_draws']} draws per recording, seed {protocol['bootstrap_seed_base']} + scenario. Independent whole-pass resampling within fixed recordings, shared across policies and endpoints. Each draw recalculates the relevant ratio(s).",
        "bands": "Nominal 95% bootstrap using the higher quantile of maximum centered absolute deviations for the two encoders at each endpoint, GPS probe count, comparator and cohort separately. No joint claim across endpoints, cohorts or settings. Rates clipped to [-100,100] pp.",
        "few_passes": "For a single recording with fewer than eight passes, rate limits are the full range and dB limits are omitted. The fixed-recording pooled resampling includes all constituent passes, including the three in Scenario 6.",
        "bounded": "Independent passes conditional on sizes and fitted policies. Hoeffding with error .05/4 per tail and contrast, half-width 100 sqrt(2 log(4/.05) sum(w_g^2)) pp. w_g is the observed pass contribution to the stated weighting. Each pass contributes a difference in [-100w_g,100w_g]; no conditioning on realized adaptive commands. Fixed-size conditional estimand can differ from the variable-size bootstrap estimand.",
        "sensitivity": "Each stationary receiver coordinate removed in turn. Scenarios 3 and 4 share one coordinate; Scenarios 2 and 8 respectively share with design Scenarios 1 and 9. Site deletions and pass deletions are descriptive sensitivity checks. No model for new sites, sessions or refitting.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        for name, rows in [("records", recording_rows), ("pass_deletions", deletions), ("pooled", pooled),
                           ("descriptive_counts", descriptive_counts(sweeps))]:
            for row in rows:
                for key, value in row.items():
                    if isinstance(value, (float, np.floating)):
                        row[key] = f"{value:.9f}"
            write_csv(stage / (name + ".csv"), rows)
        (stage / "methods.json").write_text(json.dumps(methods, indent=2) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the paired reports")
    parser.add_argument("--sweeps", type=Path, default=SWEEPS, help="Paired sweep CSV from the guided replay")
    args = parser.parse_args()
    write_reports(args.output, args.sweeps)
