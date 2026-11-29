"""Fit road intervals and one receive beam per interval on training data."""

import numpy as np


def learn_segments(train_position, covered, bits):
    """Maximize covered training frames using at most 2**bits contiguous segments.

    Return ordered internal cuts and a beam index for every segment. Encode a
    new position with np.searchsorted(cuts, position, side="right").
    """
    position = np.asarray(train_position, dtype=float)
    hits = np.asarray(covered, dtype=bool)
    if (position.ndim != 1 or position.size == 0 or not np.isfinite(position).all()
            or hits.ndim != 2 or hits.shape[0] != position.size or hits.shape[1] == 0):
        raise ValueError("Expected finite training positions and a matching frame-by-beam matrix")
    if not isinstance(bits, (int, np.integer)) or not 0 <= bits <= 4:
        raise ValueError("Location-report payload must be an integer from 0 to 4 bits")

    order = np.argsort(position, kind="stable")
    road = position[order]
    candidates = np.unique(np.quantile(road, np.arange(1, 64) / 64))
    # A cut assigns ties to its right. Keep the lowest candidate if several
    # cuts induce the same split on training frames.
    boundary_rows, first = np.unique(np.searchsorted(road, candidates, side="left"),
                                     return_index=True)
    internal = (boundary_rows > 0) & (boundary_rows < road.size)
    cuts = candidates[first[internal]]
    rows = np.r_[0, boundary_rows[internal], road.size]
    edges = len(rows)
    prefix = np.vstack([np.zeros(hits.shape[1], dtype=np.int64),
                        np.cumsum(hits[order], axis=0, dtype=np.int64)])[rows]
    min_frames = min(road.size, max(5, (road.size + 99) // 100))
    limit = min(2 ** int(bits), edges - 1, road.size // min_frames)

    # For each feasible interval [start, end), store its strongest beam by
    # empirical coverage. np.argmax breaks ties by the lowest beam index.
    rewards = np.full((edges, edges), -1, dtype=int)
    beams = np.zeros((edges, edges), dtype=int)
    for end in range(1, edges):
        starts = np.flatnonzero(rows[end] - rows[:end] >= min_frames)
        counts = prefix[end] - prefix[starts]
        beams[starts, end] = counts.argmax(axis=1)
        rewards[starts, end] = counts[np.arange(len(starts)), beams[starts, end]]

    scores = np.full((limit + 1, edges), -1, dtype=int)
    previous = np.full_like(scores, -1)
    scores[0, 0] = 0
    for segments in range(1, limit + 1):
        for end in range(segments, edges):
            starts = np.flatnonzero((scores[segments - 1, :end] >= 0)
                                    & (rewards[:end, end] >= 0))
            if starts.size:
                values = scores[segments - 1, starts] + rewards[starts, end]
                best = values.argmax()  # earliest feasible predecessor on a tie
                scores[segments, end] = values[best]
                previous[segments, end] = starts[best]

    segments = int(scores[:, -1].argmax())  # fewer segments on a tie
    end = edges - 1
    selected_beams = []
    selected_cuts = []
    for k in range(segments, 0, -1):
        start = previous[k, end]
        selected_beams.append(beams[start, end])
        if start:
            selected_cuts.append(cuts[start - 1])
        end = start
    return np.array(selected_cuts[::-1], dtype=float), np.array(selected_beams[::-1], dtype=int)
