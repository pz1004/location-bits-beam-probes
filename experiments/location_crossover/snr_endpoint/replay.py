"""Retrospective, training-floor rescoring and modeled link costs for frozen commands."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from baselines.location_bits import DEFAULT_DATA

from ..acquisition_tracking.cohorts import load_cohort
from ..acquisition_tracking.replay import TRANSFER_DATA
from ..acquisition_tracking.tracker import POWER_RATIO
from ..all_pairs_review import read_rows
from ..power_correction.hybrid_scores import index_traces
from ..power_correction.replay import index_guided
from ..run import HERE, METHODS, write_csv

SCENARIOS = (*range(2, 9), 34)
FOLDER = Path(__file__).resolve().parent


def floor_fit(power):
    minima = power.min(axis=1)
    reference = float(minima.mean())
    if reference <= 0:
        raise ValueError("Training mean of sweep minima must be positive")
    # A deterministic lowest decile even in the presence of peak-power ties.
    bottom = np.argsort(power.max(axis=1), kind="stable")[
        : int(np.ceil(len(power) / 10))
    ]
    return reference, np.median(minima), np.median(power[bottom], axis=0), bottom


def order_rows(rows, cohort, keys):
    index = {int(r["id"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate sweep identity")
    aligned = [index[int(i)] for i in cohort.ids]
    if not np.array_equal(cohort.passes, [int(i["pass_id"]) for i in aligned]):
        raise ValueError("Sweep pass changed")
    return np.asarray([[int(r[k]) for k in keys] for r in aligned])


def actions(cohort, guided, hybrid, menu_path, extra_path):
    sc = cohort.scenario
    result = {}
    for enc in METHODS:
        g = [guided[sc, int(i), enc] for i in cohort.ids]
        h = [hybrid[sc, int(p), int(i), enc] for p, i in zip(cohort.passes, cohort.ids)]
        specs = [
            (enc, g, ["first"], "first_power"),
            ("guided_" + enc, g, ["first", "second"], "guided_power"),
            ("same_menu_" + enc, g, ["control_1", "control_2"], "same_menu_pair_power"),
            ("hybrid_" + enc, h, ["hybrid_1", "hybrid_2"], "hybrid_power"),
            ("matched_" + enc, h, ["matched_1", "matched_2"], "matched_power"),
            ("fixed", g, ["fixed_1", "fixed_2"], "fixed_power"),
            ("selected_radio", g, ["selected_1", "selected_2"], "selected_radio_power"),
        ]
        for name, rows, keys, field in specs:
            command = order_rows(rows, cohort, keys)
            power = np.take_along_axis(cohort.power, command, axis=1).max(axis=1)
            np.testing.assert_array_equal(power, [float(r[field]) for r in rows])
            result[name] = command
        if menu_path:
            rows = [
                r
                for r in read_rows(menu_path)
                if int(r["scenario"]) == sc and r["encoder"] == enc
            ]
            result["selected_menu_" + enc] = order_rows(
                rows, cohort, ["first", "second"]
            )
    if extra_path:
        rows = [r for r in read_rows(extra_path) if int(r["scenario"]) == sc]
        fields = ["menu_index_2", "cells_2"]
        for f in fields:
            result[f] = order_rows(rows, cohort, [f])
    if sc == 34:
        rows = read_rows(HERE / "scenario34_payload/results/actions.csv")
        native = order_rows(rows, cohort, ["cells_2"])
        if "cells_2" in result:
            np.testing.assert_array_equal(native, result["cells_2"])
        result["cells_2"] = native
    for c in result.values():
        if np.any((c < 0) | (c >= 64)):
            raise ValueError("Invalid 64-beam index")
    return result


def percentile90(loss, passes, draws=10000):
    """Exact linear quantile per bootstrap resample without expanding repeated sweeps."""
    order = np.argsort(loss, kind="stable")
    vals = loss[order]
    _, groups = np.unique(passes[order], return_inverse=True)
    count = groups.max() + 1
    rng = np.random.default_rng(2026)
    samples = rng.multinomial(count, np.full(count, 1 / count), size=draws)
    cumulative = np.cumsum(np.eye(count, dtype=int)[groups], axis=0)
    totals = samples @ cumulative[-1]
    rank = 0.9 * (totals - 1)

    def at_rank(target):
        low = np.zeros(draws, dtype=int)
        high = np.full(draws, len(loss) - 1)
        while (high > low).any():
            mid = (high + low) // 2
            before = np.einsum("ij,ij->i", cumulative[mid], samples) <= target
            low = np.where(before, mid + 1, low)
            high = np.where(before, high, mid)
        return vals[low]

    first, last = at_rank(np.floor(rank)), at_rank(np.ceil(rank))
    est = first + (last - first) * (rank - np.floor(rank))
    return np.quantile(est, [0.025, 0.975]).tolist()


def cost_rows(sc, commands, retained, peak, floor):
    rows = []
    for snr in ("floor", "fixed10", "fixed20"):

        def spectral(p):
            if snr == "floor":
                return np.log2(1 + np.maximum(p - floor, 0) / floor).mean()
            level = 10 ** (float(snr[5:]) / 10)
            return np.log2(1 + level * p / peak).mean()

        radio = spectral(retained["selected_radio"])
        for name, cmd in commands.items():
            eff = spectral(retained[name])
            k = cmd.shape[1]
            # Only policies using a location message pay its incremental cost.
            sends = name in METHODS or name.startswith(
                ("guided_", "hybrid_", "cells_", "menu_index_")
            )
            for update in (100.0, 20.0):
                for label, probe, message in [
                    ("serial_pre", 1000 / (9.2 * 64), 0),
                    ("nr_pre", 0.0089, 0),
                    ("nr_one", 0.0089, 0.0089),
                    ("nr_two", 0.0089, 0.0178),
                    ("nr_two_wait", 0.0089, 1 + 0.0178),
                ]:
                    used_message = message if sends else 0
                    base = radio * (1 - 2 * probe / update)
                    net = eff * (1 - (k * probe + used_message) / update)
                    tstar = (
                        update - k * probe - (update - 2 * probe) * radio / eff
                        if eff > 0
                        else -np.inf
                    )
                    rows.append(
                        dict(
                            scenario=sc,
                            policy=name,
                            probes=k,
                            snr=snr,
                            update_ms=update,
                            regime=label,
                            probe_ms=probe,
                            message_ms=used_message,
                            spectral_efficiency=eff,
                            rate_bps_hz=net,
                            radio_bps_hz=base,
                            delta_percent=100 * (net / base - 1),
                            break_even_message_ms=tstar,
                        )
                    )
    return rows


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (
        floor_rows,
        beam_rows,
        passes_out,
        summaries,
        headroom,
        pricing,
        diagnostics,
        features,
        p90,
    ) = ([] for _ in range(9))
    guided = index_guided()
    hybrid = index_traces()
    for sc in SCENARIOS:
        train = load_cohort(sc, "fit", args.position_data, args.transfer_data)
        floor, med, beam_floor, bottom = floor_fit(train.power)
        test = load_cohort(sc, "test", args.position_data, args.transfer_data)
        commands = actions(test, guided, hybrid, args.menu_actions, args.extra_actions)
        peak = test.power.max(axis=1)
        ratio = 10 * np.log10(peak / floor)
        corrected = np.maximum(test.power - beam_floor, 0)
        good = corrected.max(axis=1) > 0
        strata = {
            "lo": ratio < 6,
            "mid": (ratio >= 6) & (ratio < 10),
            "hi": ratio >= 10,
        }
        raw = {
            name: np.take_along_axis(test.power, cmd, axis=1).max(axis=1)
            for name, cmd in commands.items()
        }
        flat = peak / np.median(test.power, axis=1) <= 10**0.3
        counts = dict(
            scenario=sc,
            training=len(train.ids),
            test=len(test.ids),
            passes=len(np.unique(test.passes)),
            floor_mean=floor,
            floor_median=med,
            training_bottom=len(bottom),
            zero_corrected_peak=int((~good).sum()),
        )
        for gate in (6, 10):
            mask = ratio >= gate
            counts.update(
                {
                    f"ge{gate}_sweeps": int(mask.sum()),
                    f"ge{gate}_passes": len(np.unique(test.passes[mask])),
                    f"median_floor_ge{gate}_sweeps": int(
                        np.sum(peak / med >= 10 ** (gate / 10))
                    ),
                }
            )
        floor_rows.append(counts)
        for j, val in enumerate(beam_floor):
            beam_rows.append(dict(scenario=sc, beam=j, training_beam_floor=val))
        for i in range(len(test.ids)):
            features.append(
                dict(
                    scenario=sc,
                    id=test.ids[i],
                    pass_id=test.passes[i],
                    peak=peak[i],
                    peak_to_floor_db=ratio[i],
                    corrected_peak=corrected[i].max(),
                    flat=int(flat[i]),
                )
            )
        if sc == 34:
            for name in (*METHODS, "fixed", "selected_radio"):
                commands_flat = commands[name][flat]
                # Choose the retained beam on raw powers for two-probe policies.
                v = np.take_along_axis(test.power[flat], commands_flat, axis=1)
                winner = commands_flat[np.arange(len(v)), v.argmax(axis=1)]
                relative = 10 * np.log10(beam_floor[winner] / np.median(beam_floor))
                for pid in np.unique(test.passes[flat]):
                    val = relative[test.passes[flat] == pid]
                    diagnostics.append(
                        dict(
                            scenario=sc,
                            policy=name,
                            pass_id=pid,
                            n=len(val),
                            mean_floor_difference_db=val.mean(),
                            below=int((val < 0).sum()),
                            equal=int((val == 0).sum()),
                            above=int((val > 0).sum()),
                        )
                    )
        for scoring, power, valid in [
            ("raw", test.power, np.ones(len(peak), dtype=bool)),
            ("beam_floor", corrected, good),
        ]:
            ref = power.max(axis=1)
            flags = {}
            groups = {
                "all": valid,
                "ge6": valid & (ratio >= 6),
                "ge10": valid & (ratio >= 10),
            }
            for name, cmd in commands.items():
                p = np.take_along_axis(power, cmd, axis=1).max(axis=1)
                miss = p < ref * POWER_RATIO
                loss = np.full(len(p), np.inf)
                np.log10(
                    np.divide(ref, p, out=np.ones_like(p), where=p > 0),
                    out=loss,
                    where=p > 0,
                )
                loss *= 10
                flags[name] = miss
                for label, mask in groups.items():
                    if not mask.any():
                        continue
                    n = int(mask.sum())
                    miss_n = int(miss[mask].sum())
                    pass_count = len(np.unique(test.passes[mask]))
                    summaries.append(
                        dict(
                            scenario=sc,
                            group=label,
                            scoring=scoring,
                            policy=name,
                            sweeps=n,
                            passes=pass_count,
                            misses=miss_n,
                            zero_retained=int((p[mask] == 0).sum()),
                            mean_loss_db=float(loss[mask].mean()),
                        )
                    )
                    for pid in np.unique(test.passes[mask]):
                        keep = mask & (test.passes == pid)
                        losses = loss[keep]
                        passes_out.append(
                            dict(
                                scenario=sc,
                                pass_id=pid,
                                group=label,
                                scoring=scoring,
                                policy=name,
                                sweeps=int(keep.sum()),
                                misses=int(miss[keep].sum()),
                                loss_sum_db=float(losses.sum()),
                            )
                        )
                    if scoring == "raw" and name in (
                        *METHODS,
                        "guided_learned",
                        "guided_equal_frequency",
                        "fixed",
                        "selected_radio",
                        "hybrid_learned",
                        "hybrid_equal_frequency",
                        "selected_menu_learned",
                        "selected_menu_equal_frequency",
                        "cells_2",
                        "menu_index_2",
                    ):
                        # Continuous P90 with the same interpolation convention for point and interval.
                        low, high = percentile90(loss[mask], test.passes[mask])
                        point = np.quantile(loss[mask], 0.9)
                        p90.append(
                            dict(
                                scenario=sc,
                                group=label,
                                policy=name,
                                sweeps=n,
                                passes=pass_count,
                                p90_db=point,
                                low_db=low,
                                high_db=high,
                            )
                        )
            for baseline in ("fixed", "selected_radio"):
                for arm in commands:
                    for label, st in strata.items():
                        m = st & valid
                        a = flags[arm][m]
                        b = flags[baseline][m]
                        repairs = int((~a & b).sum())
                        new = int((a & ~b).sum())
                        headroom.append(
                            dict(
                                scenario=sc,
                                scoring=scoring,
                                stratum=label,
                                baseline=baseline,
                                policy=arm,
                                sweeps=int(m.sum()),
                                baseline_misses=int(b.sum()),
                                policy_misses=int(a.sum()),
                                repairs=repairs,
                                new_misses=new,
                                net_saved=repairs - new,
                            )
                        )
        pricing.extend(cost_rows(sc, commands, raw, peak, floor))
    flat_signs = []
    for name in (*METHODS, "fixed", "selected_radio"):
        subset = [r for r in diagnostics if r["policy"] == name]
        means = np.array([r["mean_floor_difference_db"] for r in subset])
        weights = np.array([r["n"] for r in subset])
        negative = int((means < 0).sum())
        active = int((means != 0).sum())
        # One-sided exact sign test for lower floors, across independent pass means.
        p = sum(math.comb(active, k) for k in range(negative, active + 1)) / 2**active
        flat_signs.append(
            dict(
                scenario=34,
                policy=name,
                sweeps=sum(weights),
                passes=len(means),
                mean_floor_offset_db=np.average(means, weights=weights),
                passes_below=negative,
                passes_equal=len(means) - active,
                passes_above=active - negative,
                p_lower_one_sided=p,
            )
        )
    reports = [
        ("floors", floor_rows),
        ("beam_floors", beam_rows),
        ("passes", passes_out),
        ("summaries", summaries),
        ("headroom", headroom),
        ("pricing", pricing),
        ("flat_beams_34", diagnostics),
        ("flat_sign_test", flat_signs),
        ("features", features),
        ("p90", p90),
    ]
    for name, rows in reports:
        write_csv(out / (name + ".csv"), rows)
    archive = {
        name + ".csv": hashlib.sha256((out / (name + ".csv")).read_bytes()).hexdigest()
        for name, _ in reports
    }
    (out / "digests.json").write_text(json.dumps(archive, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer-data", type=Path, default=TRANSFER_DATA)
    parser.add_argument("--output", type=Path, default=FOLDER / "results")
    parser.add_argument(
        "--menu-actions",
        type=Path,
        default=HERE / "round4_inference/results/menu_sweeps.csv",
    )
    parser.add_argument(
        "--extra-actions", type=Path, default=HERE / "payload_floor/results/actions.csv"
    )
    run(parser.parse_args())
