"""Check the payload archive and rebuild its published counts and paired bands offline."""

import json
from pathlib import Path

import numpy as np

from ..intervals import confidence_bands
from ..run import HERE
from ..scenario34_gap import FREEZE_SHA
from ..transfer_32_33.replay import digest
from ..verify_archive import read_rows

FOLDER = Path(__file__).resolve().parent
ARCHIVE = FOLDER / "results"
# Pinned after an independent native-data check of all 814 action rows and
# 810 outcome rows. The post-scoring sweep digest is separate from the freeze.
PAYLOAD_FREEZE = "9709dc4e46be0eae6b1fad69a109a5eea94b708c060921bab46778e67149cf6f"
SCORED_SWEEPS = "a1bc170153559faeaf461d458d2c64acd4ba5cdcc9ed4b38c161f6903ae03bff"
RADIOS = ("fixed_radio", "radio_tracker")
KEY = ("id", "pass_id", "gps_id", "lag_us")


def index(rows, keys):
    lookup = {tuple(r[k] for k in keys): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError(f"Duplicate archived key {keys}")
    return lookup


def verify():
    blind = HERE / "scenario34_results"
    model = json.loads((ARCHIVE / "freeze.json").read_text())
    prior = json.loads((blind / "freeze.json").read_text())
    hashes = {blind / "freeze.json": FREEZE_SHA, blind / "actions.csv": prior["action_sha256"],
              ARCHIVE / "freeze.json": PAYLOAD_FREEZE, ARCHIVE / "sweeps.csv": SCORED_SWEEPS,
              ARCHIVE / "actions.csv": model["action_sha256"]}
    hashes.update({FOLDER / name: value for name, value in model["source_sha256"].items()})
    if model["original_blind_freeze_sha256"] != FREEZE_SHA or any(digest(p) != s for p, s in hashes.items()):
        raise ValueError("Source, actions, score file or freeze differs from the checked archive")
    actions = index(read_rows(ARCHIVE / "actions.csv"), KEY)
    blind_actions = index(read_rows(blind / "actions.csv"), KEY)
    sweeps = index(read_rows(ARCHIVE / "sweeps.csv"), KEY)
    original = index(read_rows(blind / "score/target_outcomes.csv"), KEY)
    neural = index(read_rows(HERE / "full_coordinate_s34/results/sweeps.csv"), KEY)
    radio = index([r for r in read_rows(HERE / "radio_selection/results/score/sweeps.csv") if r["scenario"] == "34"],
                  ("id", "pass_id"))
    if (actions.keys() != blind_actions.keys() or sweeps.keys() != original.keys() or sweeps.keys() != neural.keys()
            or radio.keys() != {k[:2] for k in sweeps} or not sweeps.keys() <= actions.keys()):
        raise ValueError("Original and payload GPS/scored targets disagree")
    for k, a in actions.items():
        if (a["equal_frequency_2"] != blind_actions[k]["equal"] or a["learned_2"] != blind_actions[k]["learned"]
                or any(int(a[name]) not in spec["beams"] for name, spec in model["maps"].items())):
            raise ValueError(f"Invalid committed command at target {k}")
    for k, s in sweeps.items():
        if ((s["equal_frequency_2"], s["learned_2"], s["fixed_radio"]) !=
                tuple(original[k][p + "_missed"] for p in ("equal", "learned", "radio"))
                or s["radio_tracker"] != radio[k[:2]]["selected_radio_missed"]
                or s["full_coordinate"] != neural[k]["neural"]):
            raise ValueError(f"Blind, tracker or neural comparator differs at target {k}")

    names = list(model["maps"])
    all_methods = names + [*RADIOS, "full_coordinate"]
    passes = read_rows(ARCHIVE / "passes.csv")
    if ([int(p["pass_id"]) for p in passes] != prior["test_pass_ids"] or len(passes) != 8
            or len(sweeps) != 810 or len(actions) != 814):
        raise ValueError("The original evaluation cohort changed")
    sizes, counts = [], []
    for p in passes:
        block = [s for s in sweeps.values() if s["pass_id"] == p["pass_id"]]
        flags = np.array([[int(s[n]) for n in all_methods] for s in block])
        if not np.isin(flags, (0, 1)).all():
            raise ValueError("Invalid miss indicator")
        sizes.append(len(block))
        counts.append(flags.sum(axis=0))
        np.testing.assert_array_equal(counts[-1], [int(p[n]) for n in all_methods])
        if len(block) != int(p["n"]):
            raise ValueError("Pass denominator differs")
    count_matrix = np.asarray(counts)
    n = sum(sizes)
    totals = dict(zip(all_methods, count_matrix.sum(axis=0), strict=True))
    summaries = index(read_rows(ARCHIVE / "summary.csv"), ("encoder", "bits"))
    intervals = index(read_rows(ARCHIVE / "contrasts.csv"), ("encoder", "bits", "comparator"))
    families = [n.rsplit("_", 1) for n in names]
    if (summaries.keys() != {tuple(f) for f in families}
            or intervals.keys() != {(*f, c) for f in families for c in RADIOS}):
        raise ValueError("Expected one summary and two radio contrasts for every encoder and budget")
    plan = json.loads((HERE / "protocol.json").read_text())
    contrasts = [(n, c) for n in names for c in RADIOS]
    delta = np.stack([count_matrix[:, all_methods.index(n)] - count_matrix[:, all_methods.index(c)]
                      for n, c in contrasts], axis=1)
    estimates = 100 * np.asarray(confidence_bands(sizes, delta, plan, 34))
    for j, (name, comparator) in enumerate(contrasts):
        key = tuple(name.rsplit("_", 1))
        s, ci = summaries[key], intervals[(*key, comparator)]
        beams = model["maps"][name]["beams"]
        expected = {"misses": totals[name], "n": n, "passes": len(passes), "regions": len(beams),
                    "distinct_menu_beams": len(set(beams)), "distinct_scored_beams": len({actions[k][name] for k in sweeps}),
                    **{c: totals[c] for c in (*RADIOS, "full_coordinate")}}
        if (any(int(s[k]) != v for k, v in expected.items()) or int(ci["gps_misses"]) != totals[name]
                or int(ci["comparator_misses"]) != totals[comparator] or int(ci["sweeps"]) != n
                or int(ci["passes"]) != len(passes)):
            raise ValueError(f"Archived totals disagree at {key}, {comparator}")
        observed = [float(ci[k]) for k in ("difference_pp", "simultaneous_low_pp", "simultaneous_high_pp")]
        np.testing.assert_allclose(estimates[:, j], observed, rtol=0, atol=1e-12)


if __name__ == "__main__":
    verify()
    print("Scenario 34 payload freeze, 814 actions, 810 scored targets, 21 maps and 42 paired intervals agree.")
