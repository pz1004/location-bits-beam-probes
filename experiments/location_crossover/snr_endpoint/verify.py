"""Check the archived floor, endpoint, headroom, and rate summaries without raw data."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..all_pairs_review import read_rows
from .replay import FOLDER, percentile90


def verify(folder):
    for name, digest in json.loads((folder / "digests.json").read_text()).items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed endpoint archive {name}")
    lookup = defaultdict(list)
    fields = ("scenario", "group", "scoring", "policy")
    for row in read_rows(folder / "passes.csv"):
        lookup[tuple(row[k] for k in fields)].append(row)
    for row in read_rows(folder / "summaries.csv"):
        passes = lookup[tuple(row[k] for k in fields)]
        n = int(row["sweeps"])
        if (
            len(passes) != int(row["passes"])
            or sum(int(p["sweeps"]) for p in passes) != n
            or sum(int(p["misses"]) for p in passes) != int(row["misses"])
            or not np.isclose(
                sum(float(p["loss_sum_db"]) for p in passes) / n,
                float(row["mean_loss_db"]),
            )
        ):
            raise ValueError(
                f"Passes do not reconcile for {tuple(row[k] for k in fields)}"
            )
    for row in read_rows(folder / "headroom.csv"):
        net = int(row["net_saved"])
        if net != int(row["baseline_misses"]) - int(row["policy_misses"]) or net != int(
            row["repairs"]
        ) - int(row["new_misses"]):
            raise ValueError("Headroom or new-miss count does not reconcile")
    for row in read_rows(folder / "pricing.csv"):
        eff, rate, base, probe, update, msg = [
            float(row[k])
            for k in (
                "spectral_efficiency",
                "rate_bps_hz",
                "radio_bps_hz",
                "probe_ms",
                "update_ms",
                "message_ms",
            )
        ]
        probes = int(row["probes"])
        break_even = float(row["break_even_message_ms"])
        if not (
            np.isclose((1 - (probes * probe + break_even) / update) * eff, base)
            and np.isclose((1 - (probes * probe + msg) / update) * eff, rate)
            and np.isclose(100 * (rate / base - 1), float(row["delta_percent"]))
        ):
            raise ValueError(f"Incorrect modeled break-even cost for {row['policy']}")
    features = read_rows(folder / "features.csv")
    if (
        len({(r["scenario"], r["id"], r["pass_id"]) for r in features}) != 4159
        or len(features) != 4159
    ):
        raise ValueError("Different evaluation cohort")
    # Directly expand whole-pass draws on tied losses and unequal sizes to check rank interpolation.
    losses = np.array([1.0, 5.0, 2.0, 2.0, 4.0, 6.0, 9.0, 6.0, 4.0, 12.0])
    passes = np.array([4, 4, 8, 8, 8, 10, 12, 12, 12, 12])
    groups = np.unique(passes)
    draws = 1000
    weights = np.random.default_rng(2026).multinomial(4, [0.25] * 4, size=draws)
    direct = []
    for w in weights:
        values = np.concatenate(
            [np.tile(losses[passes == g], m) for g, m in zip(groups, w, strict=True)]
        )
        direct.append(np.quantile(values, 0.9))
    np.testing.assert_allclose(
        percentile90(losses, passes, draws), np.quantile(direct, [0.025, 0.975])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=FOLDER / "results")
    verify(parser.parse_args().archive)
    print(
        "Verified endpoint archive, pass sums, rate break-even identities, and weighted quantiles."
    )
