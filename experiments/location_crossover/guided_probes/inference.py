"""Compare each guided two-probe policy with the frozen validation-selected radio receiver."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..all_pairs_review import read_rows
from ..intervals import confidence_bands
from ..run import HERE, METHODS, write_csv


def compare_passes(scenario, groups, protocol, across):
    """Use the recorded sweep weights and shared pass draws for both encoders."""
    pass_ids = sorted({p for p, _ in groups})
    sizes, counts, radio = [], [], []
    for p in pass_ids:
        rows = [groups[p, encoder] for encoder in METHODS]
        denominators = {row[0] for row in rows}
        radio_counts = {row[2] for row in rows}
        if len(denominators) != 1 or len(radio_counts) != 1:
            raise ValueError(f"Unpaired guided policies in Scenario {scenario}, pass {p}")
        sizes.append(rows[0][0])
        counts.append([row[1] for row in rows])
        radio.append(rows[0][2])
    sizes = np.asarray(sizes)
    counts = np.asarray(counts)
    radio = np.asarray(radio)
    deltas = counts - radio[:, None]
    point, low, high = confidence_bands(sizes, deltas, protocol, scenario)
    _, low_all, high_all = confidence_bands(sizes, deltas, across, scenario)
    sweeps = int(sizes.sum())
    summary, deletions = [], []
    for j, encoder in enumerate(METHODS):
        change = deltas[:, j]
        total = int(change.sum())
        kept_deltas = total - change
        kept_rates = 100 * kept_deltas / (sweeps - sizes)
        for i, p in enumerate(pass_ids):
            deletions.append(dict(scenario=scenario, encoder=encoder, omitted_pass=p,
                                  passes=len(pass_ids) - 1, sweeps=int(sweeps - sizes[i]),
                                  difference_misses=int(kept_deltas[i]), difference_pp=kept_rates[i]))
        summary.append(dict(scenario=scenario, encoder=encoder, passes=len(pass_ids), sweeps=sweeps,
                            guided_misses=int(counts[:, j].sum()), selected_radio_misses=int(radio.sum()),
                            difference_misses=total, difference_pp=100 * point[j],
                            simultaneous_low_pp=100 * low[j], simultaneous_high_pp=100 * high[j],
                            adjusted_low_pp=100 * low_all[j], adjusted_high_pp=100 * high_all[j],
                            guided_win_passes=int((change < 0).sum()), tied_passes=int((change == 0).sum()),
                            radio_win_passes=int((change > 0).sum()), deletion_min_misses=int(kept_deltas.min()),
                            deletion_max_misses=int(kept_deltas.max()), deletion_min_pp=kept_rates.min(),
                            deletion_max_pp=kept_rates.max()))
    return summary, deletions


def native_scenario2(sweeps):
    native = {int(r["release_row"]): r for r in
              read_rows(HERE / "native_split_sensitivity/results/sweeps.csv")}
    seen, groups = set(), {}
    for r in sweeps:
        if int(r["scenario"]) != 2:
            continue
        beam_map, target = r["encoder"], int(r["id"])
        saved = native[target]
        if ((target, beam_map) in seen or beam_map not in METHODS
                or int(saved["release_group"]) != int(r["pass_id"])
                or int(saved["release_radio_missed"]) != int(r["selected_radio_miss"])):
            raise ValueError(f"Scenario 2 sweep does not match native audit at {target}")
        seen.add((target, beam_map))
        key = int(saved["native_sequence"]), beam_map
        cluster = groups.setdefault(key, [0, 0, 0])
        cluster[0] += 1
        cluster[1] += int(r["guided_miss"])
        cluster[2] += int(saved["native_radio_missed"])
    if len(seen) != len(native) * len(METHODS):
        raise ValueError("Incomplete Scenario 2 native sweep join")
    return groups


def write_reports(results_dir, output_dir=None):
    """Create paired intervals and leave-one-pass-out effect sizes from the saved replay."""
    results_dir = Path(results_dir)
    output = Path(output_dir) if output_dir is not None else results_dir / "inference"
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads((HERE / "protocol.json").read_text())
    scenarios = [*protocol["scenarios"], 34]
    across = dict(protocol, confidence=1 - 0.05 / len(scenarios))
    groups = {scenario: {} for scenario in scenarios}
    for r in read_rows(results_dir / "passes.csv"):
        scenario = int(r["scenario"])
        key = int(r["pass_id"]), r["encoder"]
        if key in groups[scenario] or r["encoder"] not in METHODS:
            raise ValueError(f"Unexpected pass for Scenario {scenario}: {key}")
        groups[scenario][key] = tuple(int(r[k]) for k in ("sweeps", "guided_miss", "selected_radio_miss"))
    summary, deletions = [], []
    for scenario in scenarios:
        rows, removals = compare_passes(scenario, groups[scenario], protocol, across)
        summary.extend(rows)
        deletions.extend(removals)
    native = native_scenario2(read_rows(results_dir / "sweeps.csv"))
    native_rows, native_deletions = compare_passes(2, native, protocol, across)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "intervals"
        stage.mkdir()
        write_csv(stage / "contrasts.csv", summary)
        write_csv(stage / "pass_deletions.csv", deletions)
        write_csv(stage / "native_scenario2.csv", native_rows)
        write_csv(stage / "native_scenario2_deletions.csv", native_deletions)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--output", type=Path, help="Fresh directory, defaults to RESULTS/inference")
    args = parser.parse_args()
    write_reports(args.results, args.output)
