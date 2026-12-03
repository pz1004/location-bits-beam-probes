"""Best-beam index in the previously selected 6.7 m GPS-and-direction-matched corridor."""

import argparse
import hashlib
from pathlib import Path

from ..all_pairs_review import read_rows
from ..run import HERE, write_csv
from ..transfer_32_33 import clock_check, replay


def run(native, out):
    pairs = [
        r
        for r in read_rows(HERE / "transfer_matched/results/pairs.csv")
        if r["design"] == "primary"
    ]
    beams = {}
    for sc in (32, 33):
        ids = {int(p[f"id{sc}"]) for p in pairs}
        eligible, _ = clock_check.eligible_windows(native, sc)
        rows, power = replay.scoreable_windows(
            native, sc, [r for r in eligible if r["id"] in ids]
        )
        beams[sc] = {r["id"]: int(p.argmax()) for r, p in zip(rows, power, strict=True)}
    complete = []
    for pair in pairs:
        a, b = (int(pair[f"id{sc}"]) for sc in (32, 33))
        if a in beams[32] and b in beams[33]:
            complete.append(
                {
                    k: pair[k]
                    for k in (
                        "id32",
                        "id33",
                        "pass32",
                        "pass33",
                        "direction",
                        "x32_m",
                        "x33_m",
                    )
                }
                | {"best32": beams[32][a], "best33": beams[33][b]}
            )
    # Sorted ASCII ID pairs from the original 719 paired, complete RF outcomes.
    ids = sorted((int(r["id32"]), int(r["id33"])) for r in complete)
    encoded = "".join(f"{a},{b}\n" for a, b in ids).encode("ascii")
    if (
        hashlib.sha256(encoded).hexdigest()
        != "ae790e9d3a01fbb6a5ed9b4cd73386a3307071c708d30efd03129048dbaf654c"
    ):
        raise ValueError(
            "Complete matched targets differ from the archived transfer comparison"
        )
    write_csv(out, complete)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer-data", type=Path, default=clock_check.DEFAULT_DATA)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "results/transfer_geometry.csv",
    )
    args = parser.parse_args()
    run(args.transfer_data, args.output)
