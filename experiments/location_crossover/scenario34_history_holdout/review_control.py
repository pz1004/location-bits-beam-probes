"""Post-hoc check of a bin-2 beam-40 control on the archived Scenario 34 sweeps."""

from collections import Counter
import csv
import json

from ..scenario34_finer.unknown_gap import indexed_rows
from ..transfer_32_33.replay import digest
from .run import HERE, PARENT


def verify_control(results=HERE / "results"):
    independent = json.loads((results / "independent_check.json").read_text())
    digests = independent["checked_sha256"]
    for name, expected in digests.items():
        if digest(results / name) != expected:
            raise ValueError(f"Changed independently checked file: {name}")
    policy = json.loads((results / "freeze.json").read_text())
    if policy["actions_sha256"] != digests["actions.csv"]:
        raise ValueError("Action digest differs from the commitment in the frozen policy")

    actions = indexed_rows(results / "actions.csv")
    scores = indexed_rows(results / "score/outcomes.csv")
    masks_path = results / "score/gap_sweeps.csv"
    masks = indexed_rows(masks_path)
    blind_masks_path = PARENT / "gap_sweeps.csv"
    with blind_masks_path.open(newline="") as stream:
        blind_rows = list(csv.DictReader(stream))
    blind_masks = {int(row["target_id"]): row for row in blind_rows}
    if len(blind_masks) != len(blind_rows):
        raise ValueError("Duplicate target ID in the blind Scenario 34 archive")
    if (len(actions) != independent["matched_eligible_predictions"]
            or len(scores) != independent["matched_scored_targets"]
            or scores.keys() != masks.keys() or scores.keys() != (actions.keys() & blind_masks.keys())):
        raise ValueError("Scored sweep IDs differ across the archived tables")

    total = Counter()
    by_pass = {}
    for target, score in scores.items():
        action = actions[target]
        mask = masks[target]
        blind = blind_masks[target]
        aligned_fields = ("pass_id", "gps_id", "n_prior_times", "radio_1", "radio_2")
        if (any(score[key] != value for key, value in action.items())
                or any(mask[key] != action[key] for key in aligned_fields)
                or mask["gps_bin"] != action["bin"] or mask["history_beam"] != action["history"]
                or mask["radio_miss"] != score["radio_miss"]):
            raise ValueError(f"Misaligned actions, scores or beam mask at sweep {target}")

        fine = int(action["frozen"])
        history = int(action["history"])
        eligible = int(action["bin"]) == 2 and int(action["n_prior_times"]) >= 3
        control = 40 if eligible else fine
        hits = set(map(int, mask["successful_menu_beams"].split()))
        if (hits != set(map(int, blind["successful_learned_beams"].split()))
                or blind["learned_segment"] != "4" or blind["assigned_beam"] != action["original"]
                or blind["gps_id"] != action["gps_id"] or blind["pass_id"] != action["pass_id"]
                or blind["learned_missed"] != score["original_miss"] or blind["radio_missed"] != score["radio_miss"]):
            raise ValueError(f"Holdout mask or score differs from the blind archive at sweep {target}")
        fine_miss = fine not in hits
        history_miss = history not in hits
        control_miss = control not in hits
        if (not hits.issubset(policy["menu"])
                or int(fine_miss) != int(score["frozen_miss"])
                or int(history_miss) != int(score["history_miss"])
                or mask["history_miss"] != score["history_miss"]):
            raise ValueError(f"Beam mask disagrees with archived misses at sweep {target}")

        counts = {
            "sweeps": 1,
            "control_eligible": int(eligible),
            "history_chose_40_when_eligible": int(eligible and history == 40),
            "fine_misses": int(fine_miss),
            "control_misses": int(control_miss),
            "history_misses": int(history_miss),
            "radio_misses": int(score["radio_miss"]),
            "differing_history_control_commands": int(history != control),
            "history_repairs_vs_control": int(control_miss and not history_miss),
            "history_new_misses_vs_control": int(history_miss and not control_miss),
        }
        total.update(counts)
        pass_id = int(action["pass_id"])
        by_pass.setdefault(pass_id, Counter()).update(counts)

    expected = independent["misses"]
    if (total["fine_misses"], total["history_misses"], total["radio_misses"]) != (
            expected["frozen"], expected["history"], expected["radio"]):
        raise ValueError("Reconstructed totals differ from independently checked scores")
    return {
        "comparison": "Post hoc. Choose beam 40 in bin 2 with at least three prior GPS "
                      "timestamps. Use the frozen fine-GPS command elsewhere.",
        "archive_sha256": {**digests, "score/gap_sweeps.csv": digest(masks_path)},
        "blind_gap_sweeps_sha256": digest(blind_masks_path),
        "totals": dict(total),
        "by_pass": [{"pass_id": pass_id, **by_pass[pass_id]} for pass_id in sorted(by_pass)],
        "passes_without_scored_targets": sorted(set(policy["test_passes"]) - by_pass.keys()),
    }
