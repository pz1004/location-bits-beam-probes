"""Small deterministic checks of tracking, acquisition, and challenger ranking."""

import unittest

import numpy as np

from .tracker import _training_rule, score_tracker, verify_tracker


def fixed_policy(cutoff=None):
    return {"startup_pair": [2, 3], "depth": 4, "gap_threshold_us": cutoff,
            "challengers": [[j for j in range(64) if j != i] for i in range(64)]}


class TrackerTests(unittest.TestCase):
    def test_probe_cycle_ties_and_incumbent_change(self):
        powers = np.ones((9, 64))
        powers[:, 2] = 2
        powers[5, 0] = 2  # Tie with incumbent 2; retain the lower beam 0.
        ids = np.arange(len(powers))
        passes = np.ones(len(ids), dtype=int)
        result = score_tracker(fixed_policy(), powers, ids, passes)
        self.assertEqual(result["second"].tolist()[:6], [3, 0, 1, 3, 4, 0])
        self.assertEqual(result["chosen"].tolist()[:6], [2, 2, 2, 2, 2, 0])
        self.assertEqual((result["first"][6], result["second"][6]), (0, 1))
        self.assertEqual(verify_tracker(fixed_policy(), powers, ids, passes)["perturbed_command_changes"], 0)

    def test_resets_for_passes_holes_and_clock(self):
        ids = np.array([1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        passes = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2])
        times = np.array([0, 3, 4, 8, 9, 9, 10, 11, 12, 13, 14])
        tied = np.zeros(len(ids), dtype=bool)
        tied[7] = True  # A tie partner in the native manifest was excluded.
        powers = np.ones((len(ids), 64))
        clock = {"times_us": times, "tied": tied}
        policy = fixed_policy(cutoff=3)
        result = score_tracker(policy, powers, ids, passes, **clock)
        self.assertEqual(result["reset_reason"].tolist(), [
            "pass_start", "", "skipped_target", "clock_gap", "tied_epoch", "tied_epoch",
            "after_tied_epoch", "tied_epoch", "after_tied_epoch", "pass_start", ""])
        self.assertEqual(verify_tracker(policy, powers, ids, passes, **clock)["episodes_replayed_in_isolation"], 9)

    def test_ranking_uses_adjacent_training_transitions(self):
        powers = np.zeros((6, 64))
        powers[0, 0] = powers[2, 0] = 1
        powers[1, 5] = powers[3, 5] = 1
        powers[4:, 1] = 1
        passes = np.ones(6, dtype=int)
        tied = np.zeros(6, dtype=bool)
        fit = _training_rule(powers, np.arange(6), passes, None, tied)
        self.assertEqual(fit["challengers"][0][:2], [5, 1])
        # Both transitions from covered incumbent 0 to beam 5 now straddle holes.
        # Beams 1 and 5 tie on unconditional complementary coverage of two.
        fit = _training_rule(powers, np.array([0, 2, 3, 5, 6, 7]), passes, None, tied)
        self.assertEqual(fit["challengers"][0][:2], [1, 5])


if __name__ == "__main__":
    unittest.main()
