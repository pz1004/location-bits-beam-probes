"""Four paired menu-index contrasts at two and three bits, by outcome and SNR gate.

Each family contains both fixed payloads against both RF baselines within one
recording and endpoint. Original Scenario 34 six-budget inference remains separate.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from baselines.location_bits import DEFAULT_DATA

from ..acquisition_tracking.cohorts import load_cohort
from ..acquisition_tracking.replay import TRANSFER_DATA
from ..acquisition_tracking.tracker import POWER_RATIO
from ..all_pairs_review import read_rows
from ..power_correction.replay import index_guided
from ..round4_inference.report import family
from ..run import HERE, write_csv
from .replay import FOLDER, SCENARIOS, order_rows

POLICIES = ("menu_index_2", "menu_index_3", "fixed", "selected_radio")
CONTRASTS = [(gps, rf) for gps in POLICIES[:2] for rf in POLICIES[2:]]


def fit_endpoints(position, native, output):
    payload = HERE / "payload_floor/results"
    archive = FOLDER / "results"
    # Verify both parents before reading retained powers or aggregating them.
    for folder, files in (
        (payload, ["actions.csv", "gates.csv", "passes.csv"]),
        (archive, ["features.csv", "floors.csv", "passes.csv"]),
    ):
        manifest = json.loads((folder / "digests.json").read_text())
        for filename in files:
            if (
                hashlib.sha256((folder / filename).read_bytes()).hexdigest()
                != manifest[filename]
            ):
                raise ValueError(f"Changed parent {folder.name}/{filename}")
    commands = read_rows(payload / "actions.csv")
    gates = read_rows(payload / "gates.csv")
    original = read_rows(payload / "passes.csv")
    features = read_rows(archive / "features.csv")
    baseline = read_rows(archive / "passes.csv")
    guided = index_guided()
    floor = {
        int(r["scenario"]): float(r["floor_mean"])
        for r in read_rows(archive / "floors.csv")
    }
    pass_rows = []
    intervals = []
    counts = []
    for sc in SCENARIOS:
        cohort = load_cohort(sc, "test", position, native)
        peak = cohort.power.max(axis=1)
        rows = [r for r in commands if int(r["scenario"]) == sc]
        frecords = [r for r in features if int(r["scenario"]) == sc]
        keys = [(int(r["id"]), int(r["pass_id"])) for r in frecords]
        if keys != list(zip(cohort.ids, cohort.passes, strict=True)) or len(
            rows
        ) != len(peak):
            raise ValueError(f"Frozen identities differ in scenario {sc}")
        np.testing.assert_array_equal(peak, [float(r["peak"]) for r in frecords])
        ratio = 10 * np.log10(peak / floor[sc])
        np.testing.assert_allclose(
            ratio, [float(r["peak_to_floor_db"]) for r in frecords], atol=0, rtol=1e-14
        )
        p = {}
        for arm in POLICIES[:2]:
            action = order_rows(rows, cohort, [arm]).ravel()
            p[arm] = cohort.power[np.arange(len(peak)), action]
        g = [guided[sc, int(i), "learned"] for i in cohort.ids]
        for arm, fields, ref in [
            ("fixed", ["fixed_1", "fixed_2"], "fixed_power"),
            ("selected_radio", ["selected_1", "selected_2"], "selected_radio_power"),
        ]:
            c = order_rows(g, cohort, fields)
            p[arm] = np.take_along_axis(cohort.power, c, axis=1).max(axis=1)
            np.testing.assert_array_equal(p[arm], [float(r[ref]) for r in g])
        miss = {arm: v < peak * POWER_RATIO for arm, v in p.items()}
        loss = {arm: 10 * np.log10(peak / v) for arm, v in p.items()}
        for threshold, group in ((0, "all"), (6, "ge6"), (10, "ge10")):
            use = ratio >= threshold if threshold else np.ones(len(ratio), dtype=bool)
            pids = np.unique(cohort.passes[use])
            n = np.array([int(np.sum(use & (cohort.passes == i))) for i in pids])
            N = int(use.sum())
            for bits in (2, 3):
                gateref = next(
                    r
                    for r in gates
                    if int(r["scenario"]) == sc
                    and int(r["gate"]) == threshold
                    and int(r["bits"]) == bits
                )
                assert (
                    N == int(gateref["n"])
                    and int(miss["selected_radio"][use].sum())
                    == int(gateref["selected"])
                    and int(miss[f"menu_index_{bits}"][use].sum())
                    == int(gateref["menu_index"])
                )
            sums = {}
            for arm in POLICIES:
                sump = np.asarray(
                    [int(miss[arm][use & (cohort.passes == i)].sum()) for i in pids]
                )
                sumd = np.asarray(
                    [loss[arm][use & (cohort.passes == i)].sum() for i in pids]
                )
                sums[arm] = (sump, sumd)
                if N and group == "all":
                    col = "selected" if arm == "selected_radio" else arm
                    old = [r for r in original if int(r["scenario"]) == sc]
                    np.testing.assert_array_equal([int(r[col]) for r in old], sump)
                if N and arm != "menu_index_3":
                    chk = [
                        r
                        for r in baseline
                        if int(r["scenario"]) == sc
                        and r["scoring"] == "raw"
                        and r["policy"] == arm
                        and r["group"] == group
                    ]
                    np.testing.assert_array_equal(
                        [int(r["pass_id"]) for r in chk], pids
                    )
                    np.testing.assert_array_equal([int(r["misses"]) for r in chk], sump)
                    np.testing.assert_allclose(
                        [float(r["loss_sum_db"]) for r in chk], sumd, rtol=1e-13
                    )
                counts.append(
                    dict(
                        scenario=sc,
                        group=group,
                        policy=arm,
                        sweeps=N,
                        passes=len(n),
                        misses=int(sump.sum()),
                        mean_loss_db=sumd.sum() / N if N else "",
                    )
                )
                for pid, size, m, db in zip(pids, n, sump, sumd, strict=True):
                    pass_rows.append(
                        dict(
                            scenario=sc,
                            pass_id=int(pid),
                            group=group,
                            policy=arm,
                            sweeps=int(size),
                            misses=int(m),
                            loss_sum_db=float(db),
                        )
                    )
            if N:
                for idx, unit in enumerate(("pp", "db")):
                    family(
                        intervals,
                        group + "_raw_menu23",
                        sc,
                        [a + "-" + b for a, b in CONTRASTS],
                        n,
                        [sums[a][idx] - sums[b][idx] for a, b in CONTRASTS],
                        8,
                        unit,
                        N >= 100,
                    )
    output.mkdir(parents=True, exist_ok=True)
    supplies = {
        "menu_endpoint_passes": pass_rows,
        "menu_endpoint_counts": counts,
        "menu_endpoint_intervals": intervals,
    }
    for name, rr in supplies.items():
        write_csv(output / (name + ".csv"), rr)
    receipt = {
        name + ".csv": hashlib.sha256(
            (output / (name + ".csv")).read_bytes()
        ).hexdigest()
        for name in supplies
    }
    (output / "menu_endpoint_digests.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FOLDER / "results")
    parser.add_argument("--position-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer-data", type=Path, default=TRANSFER_DATA)
    args = parser.parse_args()
    fit_endpoints(args.position_data, args.transfer_data, args.output)
