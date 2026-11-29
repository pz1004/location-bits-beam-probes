"""Forward replay of a pre-probe GPS history correction for the frozen 24/40 commands."""

import argparse
import csv
import hashlib
import json
from bisect import bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import scenario34_freeze as parent
from .. import scenario34_inputs as inputs
from ..run import write_csv
from ..scenario34_direction.freeze import PARENT_SHA
from ..scenario34_finer import run as pilot
from ..scenario34_finer.unknown_gap import indexed_rows
from ..transfer_32_33 import replay
from .features import add_features
from .summarize import summarize

HERE = Path(__file__).resolve().parent
PROTOCOL_SHA = "4b66aa576fb1a94ff41cc66f84a7b551f14a498893818226e3f25e5a62dcd46d"
ACTION_FIELDS = ("id", "pass_id", "gps_id", "lag_us", "bin", "n_prior_times", "along_m", "cross_m",
                 "frozen", "availability", "history", "radio_1", "radio_2")


def best_beam(rows, original):
    counts = {b: sum(r["hits"][b] for r in rows) for b in (24, 40)}
    best = max(counts.values())
    return (original if counts[original] == best else max(counts, key=counts.get)), int(best)


def supported(rows):
    return len({r["pass_id"] for r in rows}) >= 2


def fit_bin(rows, original):
    rows = [r for r in rows if r["n_prior_times"] >= 3]
    rule = {"frozen": original, "availability": original, "split": None,
            "complete_with_history": len(rows), "support_passes": sorted({r["pass_id"] for r in rows})}
    if original not in (24, 40) or not supported(rows):
        return rule
    rule["availability"], best_score = best_beam(rows, original)
    for feature in ("along_m", "cross_m"):
        values = [r[feature] for r in rows]
        for threshold in np.quantile(values, (0.25, 0.5, 0.75), method="linear"):
            lower = [r for r in rows if r[feature] < threshold]
            upper = [r for r in rows if r[feature] >= threshold]
            if not (supported(lower) and supported(upper)):
                continue
            low_beam, low_hits = best_beam(lower, original)
            high_beam, high_hits = best_beam(upper, original)
            if low_hits + high_hits > best_score:
                best_score = low_hits + high_hits
                rule["split"] = {"feature": feature, "threshold_m": float(threshold),
                                 "lower": low_beam, "upper": high_beam}
    return rule


def predict(fold, train, current, original_actions):
    cuts = fold["cuts_road_coordinate"]
    rules = [fit_bin([r for r in train if bisect_right(cuts, r["position"]) == idx], cell["unknown"])
             for idx, cell in enumerate(fold["fine_commands"])]
    plans = []
    for row in current:
        idx = bisect_right(cuts, row["position"])
        original = original_actions[row["id"]]
        rule = rules[idx]
        frozen = rule["frozen"]
        if (original["direction"] != "unknown" or int(original["segment"]) != 4
                or int(original["bin"]) != idx + 1 or any(frozen != int(original[k]) for k in ("signed", "pooled"))
                or fold["radio_pair"] != [int(original["radio_1"]), int(original["radio_2"])]
                or any(row[k] != int(original[k]) for k in ("pass_id", "gps_id", "lag_us"))):
            raise ValueError(f"Parent action mismatch for {row['id']}")
        available = rule["availability"] if row["n_prior_times"] >= 3 else frozen
        history = available
        split = rule["split"]
        if row["n_prior_times"] >= 3 and split:
            branch = "lower" if row[split["feature"]] < split["threshold_m"] else "upper"
            history = split[branch]
        plan = {k: row[k] for k in ("id", "pass_id", "gps_id", "lag_us", "n_prior_times", "along_m", "cross_m")}
        plans.append(dict(plan, bin=idx + 1, frozen=frozen, availability=available, history=history,
                          radio_1=fold["radio_pair"][0], radio_2=fold["radio_pair"][1]))
    return plans, rules


def run(data, out):
    if replay.digest(HERE / "protocol.json") != PROTOCOL_SHA:
        raise ValueError("History protocol changed")
    archive = pilot.HERE / "results"
    check = json.loads((archive / "independent_check.json").read_text())
    for name, sha in check["artifact_sha256"].items():
        if replay.digest(archive / name) != sha:
            raise ValueError(f"Frozen pilot artifact changed: {name}")
    folds = list(map(json.loads, (archive / "folds.jsonl").read_text().splitlines()))
    original_actions = indexed_rows(archive / "actions.csv")
    frozen = parent.verify_commitment(data, parent.DEFAULT_OUTPUT, PARENT_SHA)
    projection = frozen["models"]["projection"]
    pass_ids = list(inputs.FIT_PASS_IDS)
    windows, _ = inputs.gps_windows(data)
    development = [r for r in windows if r["pass_id"] in pass_ids]
    if parent.gps_digest(development) != frozen["fit_eligible_gps_sha256"]:
        raise ValueError("Earlier GPS differs from the original development cohort")
    opened = parent.restrict_fit_power_reads(data, development)
    annotated = inputs.annotate_directions(data, development, projection)
    position = replay.road_coordinates(annotated, projection)
    segments = np.searchsorted(frozen["models"]["learned"]["cuts"], position, side="right") + 1
    subset = [dict(r, position=float(x)) for r, x, seg in zip(annotated, position, segments, strict=True)
              if seg == 4 and r["direction"] == "unknown"]
    features = {r["id"]: r for r in add_features(data, subset, projection)}
    warmup = folds[0]["training_passes"]
    val_ids = [f["validation_pass"] for f in folds]
    if (warmup + val_ids != pass_ids or
            {i for i, r in original_actions.items() if r["direction"] == "unknown" and r["segment"] == "4"}
            != {i for i, r in features.items() if r["pass_id"] in val_ids}):
        raise ValueError("Validation folds or eligible GPS cohort differ from the original pilot")
    ids_hash, power_hash = hashlib.sha256(), hashlib.sha256()
    train, outcomes = [], []

    def read_past_or_committed(passes, plans):
        rows = [r for r in development if r["pass_id"] in passes]
        retained, powers, _ = inputs.audit_and_load(data, rows, "fit")
        ids_hash.update(np.asarray([r["id"] for r in retained], dtype="<i8").tobytes())
        power_hash.update(powers.astype("<f8").tobytes())
        for r, hit in zip(retained, pilot.successful_beams(powers), strict=True):
            idx = r["id"]
            if idx not in features:
                continue
            if plans is not None:
                plan = plans[idx]
                misses = {k + "_miss": int(not hit[plan[k]]) for k in ("frozen", "availability", "history")}
                misses["radio_miss"] = int(not (hit[plan["radio_1"]] or hit[plan["radio_2"]]))
                outcomes.append({**plan, **misses})
            train.append(dict(features[idx], hits={b: int(hit[b]) for b in (24, 40)}))

    read_past_or_committed(warmup, None)
    with (out / "actions.csv").open("x", newline="") as actions_log, (out / "folds.jsonl").open("x") as fold_log:
        writer = csv.DictWriter(actions_log, fieldnames=ACTION_FIELDS, lineterminator="\n")
        writer.writeheader()
        for fold in folds:
            p = fold["validation_pass"]
            if fold["training_passes"] != pass_ids[:pass_ids.index(p)]:
                raise ValueError(f"Fold {p} has an unexpected training prefix")
            plans, rules = predict(fold, train, [r for r in features.values() if r["pass_id"] == p], original_actions)
            writer.writerows(plans)
            actions_log.flush()
            fold_log.write(json.dumps({"validation_pass": p, "past_passes": fold["training_passes"],
                                       "unknown_eligible": len(plans), "bin_rules": rules,
                                       "action_log_sha256_to_date": replay.digest(out / "actions.csv")}) + "\n")
            fold_log.flush()
            read_past_or_committed([p], {r["id"]: r for r in plans})
    if (ids_hash.hexdigest() != frozen["training_complete_ids_sha256"]
            or power_hash.hexdigest() != frozen["training_complete_power_sha256_float64_le"]
            or len(opened) != len(development)):
        raise ValueError("Complete RF reads differ from the original 23 passes")

    originals = {i: r for i, r in indexed_rows(archive / "outcomes.csv").items()
                 if r["segment"] == "4" and r["direction"] == "unknown"}
    if len(outcomes) != 556 or {r["id"] for r in outcomes} != originals.keys():
        raise ValueError("Scored targets differ from the original 556 sweeps")
    for row in outcomes:
        old = originals[row["id"]]
        if row["frozen_miss"] != int(old["signed_miss"]) or row["radio_miss"] != int(old["radio_miss"]):
            raise ValueError("Archived miss flags differ")
    write_csv(out / "outcomes.csv", outcomes)
    result = summarize(outcomes, val_ids)
    result["audit"] = {"protocol_sha256": PROTOCOL_SHA, "parent_freeze_sha256": PARENT_SHA,
                       "inherited_pilot_sha256": check["artifact_sha256"],
                       "complete_power_sha256": power_hash.hexdigest(), "complete_ids_sha256": ids_hash.hexdigest(),
                       "source_sha256": {f: replay.digest(HERE / f) for f in ("run.py", "features.py", "summarize.py")}}
    replay.store_json(out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=replay.DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Select a fresh output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        run(args.data, stage)
        stage.rename(args.output)
