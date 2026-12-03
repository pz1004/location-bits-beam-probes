"""Recalculate main miss and mean-loss contrasts with shared restricted sign weights."""

import argparse
import csv
from collections import defaultdict

import numpy as np

from ..pass_sensitivity.statistics import paired_ratio, random_effects, t_critical
from ..run import HERE, METHODS, write_csv
from . import signflip
from .menu import LOCAL, SCENARIOS


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def column(rows, name):
    return np.array([float(r[name]) for r in rows])


def family(rows, family_name, sc, names, n, d, adjust=1, units="pp", eligible=True):
    limits = (-100.0, 100.0) if units == "pp" else (-np.inf, np.inf)
    n = np.asarray(n)
    d = np.column_stack(d)
    if units == "pp":
        d = 100 * d
    alphas = (0.05,) if adjust == 1 else (0.05, 0.05 / adjust)
    eligible = eligible and len(n) >= 8
    if eligible:
        intervals = signflip.family(n, d, alphas, limits)
    else:
        intervals = signflip.intervals(n, d, np.full(1, np.inf), alphas, limits)
    for rec in intervals:
        multiplier = round(0.05 / rec.pop("alpha"))
        name = names[rec.pop("column")]
        if name == "learned_0-equal_frequency_0":
            rec["low"] = rec["high"] = 0.0  # structurally the same trained single beam
        rows.append(
            dict(
                scenario=sc,
                family=family_name,
                contrast=name,
                unit=units,
                adjustment=multiplier,
                eligible=int(eligible),
                **rec,
            )
        )


def fixed_families():
    output = []
    budget = read("budget_radio/results/passes.csv")
    for sc in range(2, 9):
        rows = [r for r in budget if int(r["scenario"]) == sc]
        n = column(rows, "sweeps")
        for cmp, F in [("fixed", 7), ("selected_radio", 7)]:
            names = []
            d = []
            for b in range(5):
                for m in METHODS:
                    names.append(f"{m}_{b}-{cmp}")
                    d.append(column(rows, f"{m}_{b}") - column(rows, cmp))
                if cmp == "fixed":
                    names.append(f"learned_{b}-equal_frequency_{b}")
                    d.append(
                        column(rows, f"learned_{b}")
                        - column(rows, f"equal_frequency_{b}")
                    )
            family(output, cmp + "_budget", sc, names, n, d, F)
        family(
            output,
            "two_bit_fixed",
            sc,
            [m + "-fixed" for m in METHODS],
            n,
            [column(rows, m + "_2") - column(rows, "fixed") for m in METHODS],
            7,
        )
    rows = read("scenario34_results/score/pass_misses.csv")
    family(
        output,
        "blind",
        34,
        ["learned-equal", "learned-fixed"],
        column(rows, "scored"),
        [column(rows, "learned") - column(rows, k) for k in ("equal", "radio")],
    )
    return output


def pooled(blocks, seed=20261203, replicates=100000):
    """Independent signs within fixed recordings. Restrict each recording estimate
    by the same shift from its sample value, so their equal-weight average takes
    the tested value. Use a two-dimensional linear basis in this shift and bound
    its studentized bootstrap critical value. Monte Carlo is needed for >2^80
    sign patterns. This plug-in treatment of between-recording nuisance effects
    makes pooled inference approximate even under symmetric pass scores."""
    estimates = [d.sum(axis=0) / n.sum() for n, d in blocks]
    mean = np.mean(estimates, axis=0)
    cols = len(mean)
    rng = np.random.default_rng(seed)
    maxima = np.empty(replicates)
    obsvar = np.zeros(cols)
    for (n, d), e in zip(blocks, estimates, strict=True):
        err = d - n[:, None] * e
        obsvar += (err * err).sum(axis=0) * len(n) / (len(n) - 1) / n.sum() ** 2
    for start in range(0, replicates, 1000):
        length = min(1000, replicates - start)
        # f(delta)=sum signed residuals; covariance AA captures re-estimation
        # within each recording. The basis is (centered residual, n).
        A = np.zeros((length, cols))
        B = np.zeros((length, 1))
        aa = np.zeros_like(A)
        ab = np.zeros_like(A)
        bb = np.zeros_like(B)
        for (n, d), e in zip(blocks, estimates, strict=True):
            w = 1.0 - 2.0 * rng.integers(2, size=(length, len(n)))
            z = (d - n[:, None] * e) / n.sum()
            v = n / n.sum()
            u = w @ z
            t = (w @ v)[:, None]
            A += u
            B += t
            fn = (w @ (v * v))[:, None]
            fz = w @ (v[:, None] * z)
            g = len(n) / (len(n) - 1)
            aa += g * ((z * z).sum(axis=0) - 2 * u * fz + u * u * (v @ v))
            ab += g * ((z * v[:, None]).sum(axis=0) - t * fz - u * fn + u * t * (v @ v))
            bb += g * ((v @ v) - 2 * t * fn + t * t * (v @ v))
        det = aa * bb - ab * ab
        num = bb * A * A - 2 * ab * A * B + aa * B * B
        maxima[start : start + length] = np.sqrt(
            np.maximum(
                0,
                np.divide(num, det, out=np.full_like(num, np.inf), where=det > 1.0e-14),
            ).max(axis=1)
        )
    c = signflip.critical(maxima, 0.05)
    radius = c * np.sqrt(obsvar) / len(blocks)
    return mean, mean - radius, mean + radius, c


def menu_families(rows=None):
    if rows is None:
        rows = read("round4_inference/results/menu_passes.csv")
    out = []
    meta = []
    bytype = defaultdict(list)
    for sc in SCENARIOS:
        data = [
            [r for r in rows if int(r["scenario"]) == sc and r["encoder"] == m]
            for m in METHODS
        ]
        n = column(data[0], "sweeps")
        assert np.array_equal(n, column(data[1], "sweeps"))
        for label, a, b in [
            ("location_gain", "miss", "hybrid"),
            ("reach_gain", "old", "miss"),
            ("old_gain", "old", "hybrid"),
            ("guided_selectedrf_gain", "rf", "hybrid"),
        ]:
            diffs = [column(ds, a) - column(ds, b) for ds in data]
            before = len(out)
            family(out, label, sc, list(METHODS), n, diffs, 8)
            for row in out[before:]:
                # All four deltas here are savings, so positive differences win.
                row["wins"], row["losses"] = row["losses"], row["wins"]
            bytype[label].append((sc, n, 100 * np.column_stack(diffs)))
    for label, blocklist in bytype.items():
        for subgroup in ("concurrent", "all"):
            blocks = [(n, d) for sc, n, d in blocklist if sc != 34 or subgroup == "all"]
            est, lo, hi, c = pooled(blocks)
            for j, m in enumerate(METHODS):
                theta = np.array([(d[:, j]).sum() / n.sum() for n, d in blocks])
                var = np.array(
                    [paired_ratio(n, d[:, j] / 100)[1] ** 2 for n, d in blocks]
                )
                fit = random_effects(theta, var) if np.all(var > 0) else {}
                # Unweighted predictive sensitivity for a future *observed* recording
                # effect, allowing exact-zero contrasts when selection kept the old rule.
                observed_pi_half = (
                    t_critical(len(theta) - 1, 0.025)
                    * theta.std(ddof=1)
                    * np.sqrt(1 + 1 / len(theta))
                )
                meta.append(
                    {
                        "family": label,
                        "cohort": subgroup,
                        "encoder": m,
                        "recordings": len(blocks),
                        "estimate": est[j],
                        "low": lo[j],
                        "high": hi[j],
                        "critical": c,
                        "mean_re": fit.get("mean_pp"),
                        "re_low": fit.get("mean_low_pp"),
                        "re_high": fit.get("mean_high_pp"),
                        "prediction_low": fit.get("prediction_low_pp"),
                        "prediction_high": fit.get("prediction_high_pp"),
                        "observed_prediction_low": theta.mean() - observed_pi_half,
                        "observed_prediction_high": theta.mean() + observed_pi_half,
                    }
                )
    return out, meta


def endpoint_families(rows=None):
    if rows is None:
        rows = read("snr_endpoint/results/passes.csv")
    by = defaultdict(dict)
    for row in rows:
        by[row["scenario"], row["group"], row["scoring"]].setdefault(row["policy"], {})[
            int(row["pass_id"])
        ] = row
    out = []
    families = {
        "road_fixed": ("", "fixed"),
        "road_selected": ("", "selected_radio"),
        "pair_selected": ("guided_", "selected_radio"),
        "tracker_selected": ("hybrid_", "selected_radio"),
        "tracker_menu": ("hybrid_", "selected_menu_{}"),
        "tracker_ordered": ("hybrid_", "matched_{}"),
        "pair_same": ("guided_", "same_menu_{}"),
    }
    for (sc, group, scoring), policies in by.items():
        for fam, (start, end) in families.items():
            for units, field in [("pp", "misses"), ("db", "loss_sum_db")]:
                if units == "db" and scoring != "raw":
                    continue
                keys = [(start + m, end.format(m)) for m in METHODS]
                if any(a not in policies or b not in policies for a, b in keys):
                    continue
                ids = sorted(
                    set.intersection(*(set(policies[k]) for pair in keys for k in pair))
                )
                ids = [i for i in ids if int(policies[keys[0][0]][i]["sweeps"]) > 0]
                if not ids:
                    continue
                n = column([policies[keys[0][0]][i] for i in ids], "sweeps")
                d = []
                for a, b in keys:
                    for i, size in zip(ids, n, strict=True):
                        assert (
                            int(policies[a][i]["sweeps"])
                            == size
                            == int(policies[b][i]["sweeps"])
                        )
                    d.append(
                        np.array(
                            [
                                float(policies[a][i][field])
                                - float(policies[b][i][field])
                                for i in ids
                            ]
                        )
                    )
                if not np.isfinite(d).all():
                    continue
                eligible = group == "all" or (n.sum() >= 100 and len(ids) >= 8)
                family(
                    out,
                    f"{group}_{scoring}_{fam}",
                    int(sc),
                    [a + "-" + b for a, b in keys],
                    n,
                    d,
                    8,
                    units,
                    eligible,
                )
    return out


def pooled_stateless(source=None):
    if source is None:
        source = read("snr_endpoint/results/passes.csv")
    records = defaultdict(dict)
    for row in source:
        if row["group"] == "all" and row["scoring"] == "raw":
            records[int(row["scenario"]), row["policy"]][int(row["pass_id"])] = row
    output = []
    for endpoint, field, scale in [("pp", "misses", 100.0), ("db", "loss_sum_db", 1.0)]:
        for prefix, comparator in [
            ("", "selected_radio"),
            ("guided_", "selected_radio"),
            ("guided_", "same_menu_{}"),
        ]:
            for label, scenarios in [
                ("concurrent", SCENARIOS[:-1]),
                ("all", SCENARIOS),
                ("non_design", range(3, 8)),
            ]:
                blocks = []
                for sc in scenarios:
                    ids = sorted(records[sc, "selected_radio"])
                    n = column(
                        [records[sc, "selected_radio"][i] for i in ids], "sweeps"
                    )
                    differences = []
                    for method in METHODS:
                        a, b = (
                            records[sc, prefix + method],
                            records[sc, comparator.format(method)],
                        )
                        assert set(a) == set(b) == set(ids)
                        differences.append(
                            [
                                scale * (float(a[i][field]) - float(b[i][field]))
                                for i in ids
                            ]
                        )
                    blocks.append((n, np.array(differences).T))
                point, lo, hi, c = pooled(blocks)
                for j, method in enumerate(METHODS):
                    output.append(
                        {
                            "cohort": label,
                            "recordings": len(blocks),
                            "policy": prefix + method,
                            "comparator": comparator.format(method),
                            "unit": endpoint,
                            "estimate": point[j],
                            "low": lo[j],
                            "high": hi[j],
                            "critical": c,
                        }
                    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "part", choices=["base", "endpoints", "all"], default="all", nargs="?"
    )
    opts = parser.parse_args()
    root = LOCAL / "results"
    if opts.part != "endpoints":
        a, b = menu_families()
        write_csv(root / "menu_intervals.csv", a)
        write_csv(root / "menu_pooled.csv", b)
        write_csv(root / "budget_intervals.csv", fixed_families())
    if opts.part != "base":
        write_csv(root / "endpoint_intervals.csv", endpoint_families())
        write_csv(root / "stateless_pooled.csv", pooled_stateless())


if __name__ == "__main__":
    main()
