"""Assemble raw, gated and loss results for the six primary-policy comparisons."""

import argparse
from pathlib import Path

from ..all_pairs_review import read_rows
from ..run import HERE, write_csv
from .replay import FOLDER, SCENARIOS

COMPARISONS = (
    ("menu_index_2", "selected_radio", "menu23"),
    ("menu_index_3", "selected_radio", "menu23"),
    ("learned", "selected_radio", "road_selected"),
    ("guided_learned", "selected_radio", "pair_selected"),
    ("hybrid_learned", "selected_menu_learned", "tracker_menu"),
    ("hybrid_learned", "selected_radio", "tracker_selected"),
)


def assemble(archive, source, output):
    rows = read_rows(archive / "menu_endpoint_intervals.csv") + read_rows(source)
    by_key = {
        (r["scenario"], r["family"], r["contrast"], r["unit"], r["adjustment"]): r
        for r in rows
    }
    if len(by_key) != len(rows):
        raise ValueError("Duplicate contrast in endpoint archive")
    counts = read_rows(archive / "menu_endpoint_counts.csv")
    populations = {
        (r["scenario"], r["group"]): (int(r["sweeps"]), int(r["passes"]))
        for r in counts
    }
    old = read_rows(archive / "summaries.csv")
    flags = {
        (r["scenario"], r["group"], r["policy"]): int(r["misses"])
        for r in old
        if r["scoring"] == "raw"
    }
    flags.update(
        {(r["scenario"], r["group"], r["policy"]): int(r["misses"]) for r in counts}
    )
    summary = []
    for sc in map(str, SCENARIOS):
        for name, comparator, family in COMPARISONS:
            contrast = name + "-" + comparator
            for group in ("all", "ge6", "ge10"):
                n, passes = populations[sc, group]
                left = flags[sc, group, name] if n else ""
                right = flags[sc, group, comparator] if n else ""
                row = dict(
                    scenario=sc,
                    policy=name,
                    comparator=comparator,
                    family=family,
                    group=group,
                    sweeps=n,
                    passes=passes,
                    policy_misses=left,
                    comparator_misses=right,
                    eligible=int(n >= 100 and passes >= 8),
                )
                for unit in ("pp", "db"):
                    for adj in ("1", "8"):
                        ref = by_key.get(
                            (sc, f"{group}_raw_{family}", contrast, unit, adj)
                        )
                        if n and ref is None:
                            raise KeyError((sc, group, family, contrast, unit, adj))
                        if n and (
                            int(ref["sweeps"]) != n
                            or int(ref["passes"]) != passes
                            or int(ref["eligible"]) != row["eligible"]
                        ):
                            raise ValueError("Different gate or cohort in family")
                        for field in (
                            "estimate",
                            "low",
                            "high",
                            "wins",
                            "ties",
                            "losses",
                        ):
                            if adj == "8" and field not in ("low", "high"):
                                continue
                            # Insufficient data receive descriptive estimates & pass signs, with no inference.
                            valid = n and (
                                row["eligible"] or field not in ("low", "high")
                            )
                            row[
                                f"{unit}_{field}" + ("_adjusted8" if adj == "8" else "")
                            ] = ref[field] if valid else ""
                summary.append(row)
    write_csv(output, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=FOLDER / "results")
    parser.add_argument(
        "--endpoint-intervals",
        type=Path,
        default=HERE / "round4_inference/results/endpoint_intervals.csv",
    )
    parser.add_argument(
        "--output", type=Path, default=FOLDER / "results/primary_endpoints.csv"
    )
    args = parser.parse_args()
    assemble(args.archive, args.endpoint_intervals, args.output)
