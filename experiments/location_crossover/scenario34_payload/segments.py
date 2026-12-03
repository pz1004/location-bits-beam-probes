"""Extend Algorithm 1 to six bits without modifying the registered 0–4-bit source."""
import numpy as np

from baselines.road_segments import learn_segments


def learned_maps(position, covered):
    """Fit the whole nested budget search once, preserving the published tie rules."""
    order = np.argsort(position, kind="stable")
    road = position[order]
    quantiles = np.unique(np.quantile(road, np.arange(1, 64) / 64))
    boundaries, first = np.unique(np.searchsorted(road, quantiles, side="left"), return_index=True)
    internal = (boundaries > 0) & (boundaries < len(road))
    candidates = quantiles[first[internal]]
    boundaries = np.r_[0, boundaries[internal], len(road)]
    counts = np.vstack((np.zeros(covered.shape[1], dtype=int), np.cumsum(covered[order], axis=0)))
    min_size = min(len(road), max(5, (len(road) + 99) // 100))
    max_segments = min(64, len(boundaries) - 1, len(road) // min_size)

    # An interval's reward is the hit count of its best beam. Mark infeasible
    # intervals with a sufficiently negative sentinel to forbid their use.
    forbidden = -2 * (len(road) + 1)
    rewards = np.full((len(boundaries), len(boundaries)), forbidden, dtype=int)
    beams = np.zeros_like(rewards)
    for end in range(1, len(boundaries)):
        starts = np.flatnonzero(boundaries[end] - boundaries[:end] >= min_size)
        hits = counts[boundaries[end]] - counts[boundaries[starts]]
        beams[starts, end] = hits.argmax(axis=1)
        rewards[starts, end] = hits.max(axis=1)

    scores = np.full((max_segments + 1, len(boundaries)), forbidden, dtype=int)
    previous = np.zeros_like(scores)
    scores[0, 0] = 0
    for segments in range(1, max_segments + 1):
        feasible = (scores[segments - 1, :, None] >= 0) & (rewards >= 0)
        alternatives = np.where(feasible, scores[segments - 1, :, None] + rewards, forbidden)
        previous[segments] = alternatives.argmax(axis=0)  # first predecessor on a tie
        scores[segments] = alternatives.max(axis=0)

    maps = []
    for bits in range(7):
        limit = min(2**bits, max_segments)
        count = int(scores[:limit + 1, -1].argmax())  # fewer segments on a tie
        end = len(boundaries) - 1
        selected_beams = []
        selected_cuts = []
        for k in range(count, 0, -1):
            start = previous[k, end]
            selected_beams.append(beams[start, end])
            if start:
                selected_cuts.append(candidates[start - 1])
            end = start
        cuts = np.asarray(selected_cuts[::-1])
        commands = np.asarray(selected_beams[::-1])
        if bits <= 4:
            original_cuts, original_beams = learn_segments(position, covered, bits)
            np.testing.assert_array_equal(cuts, original_cuts)
            np.testing.assert_array_equal(commands, original_beams)
        maps.append((cuts, commands))
    return maps
