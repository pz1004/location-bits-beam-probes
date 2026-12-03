"""Retrospective one-probe codes with a two-dimensional GPS cell index."""

import numpy as np


SEED = 2026
STARTS = 10
MAX_ITERATIONS = 300


def squared_distances(points, centers):
    # The input has two columns, latitude and longitude in training-range units.
    return ((points[:, 0, None] - centers[:, 0]) ** 2
            + (points[:, 1, None] - centers[:, 1]) ** 2)


def lloyd(points, count, rng):
    """One k-means++ start. GPS alone determines seeds, updates and stopping."""
    size = len(points)
    centers = np.empty((count, 2))
    centers[0] = points[rng.integers(size)]
    nearest = np.full(size, np.inf)
    for j in range(1, count):
        nearest = np.minimum(nearest, ((points - centers[j - 1]) ** 2).sum(axis=1))
        cumulative = np.cumsum(nearest)
        index = np.searchsorted(cumulative, rng.random() * cumulative[-1], side="right")
        centers[j] = points[index]

    previous = None
    for iteration in range(1, MAX_ITERATIONS + 1):
        distances = squared_distances(points, centers)
        labels = distances.argmin(axis=1)
        sizes = np.bincount(labels, minlength=count)
        # With tied coordinates a mean can move into another cell. Split off
        # a point farthest from its assigned center without emptying its donor.
        for empty in np.flatnonzero(sizes == 0):
            residuals = np.where(sizes[labels] > 1, distances[np.arange(size), labels], -1.0)
            index = int(residuals.argmax())
            sizes[labels[index]] -= 1
            labels[index] = empty
            sizes[empty] += 1
        if previous is not None and np.array_equal(previous, labels):
            return centers, float(distances[np.arange(size), labels].sum()), iteration
        centers = np.column_stack([np.bincount(labels, weights=axis, minlength=count) / sizes
                                   for axis in points.T])
        previous = labels
    raise RuntimeError("Cell assignments did not stabilize within the iteration limit")


def fit_cells(gps, covered, bits):
    """Fit the cell boundaries to GPS, then maximize training coverage within each cell."""
    gps = np.asarray(gps, dtype=np.float64)
    covered = np.asarray(covered, dtype=bool)
    if (gps.ndim != 2 or gps.shape[1] != 2 or not np.isfinite(gps).all()
            or covered.shape != (len(gps), 64)):
        raise ValueError("Expected finite latitude/longitude pairs and corresponding 64-beam coverage")
    if not isinstance(bits, (int, np.integer)) or not 0 <= bits <= 6:
        raise ValueError("The Scenario 34 payload sweep uses zero through six bits")
    count = 2 ** int(bits)
    if len(np.unique(gps, axis=0)) < count:
        raise ValueError("Fewer distinct training coordinates than requested cells")
    low, high = gps.min(axis=0), gps.max(axis=0)
    if np.any(high <= low):
        raise ValueError("Each training coordinate must have positive range")
    points = (gps - low) / (high - low)
    rng = np.random.default_rng(SEED)
    starts = 1 if count == 1 else STARTS
    fits = (lloyd(points, count, rng) for _ in range(starts))
    centers, inertia, iterations = min(fits, key=lambda fit: fit[1])
    centers = centers[np.lexsort((centers[:, 1], centers[:, 0]))]
    labels = squared_distances(points, centers).argmin(axis=1)
    sizes = np.bincount(labels, minlength=count)
    if np.any(sizes == 0):
        raise ValueError("A final GPS cell has no training observation")
    # Ascending center coordinates break distance ties, lower beam indices
    # break coverage ties. Test locations never alter the training scaler.
    beams = [int(covered[labels == j].sum(axis=0).argmax()) for j in range(count)]
    return {
        "scaler_min": low.tolist(), "scaler_max": high.tolist(),
        "centers": centers.tolist(), "beams": beams, "training_cell_sizes": sizes.tolist(),
        "seed": SEED, "starts": starts, "iteration_limit": MAX_ITERATIONS,
        "selected_iterations": iterations, "training_inertia": inertia,
    }


def decode_cells(gps, model):
    """Transmit the index of the nearest training centroid and probe its assigned beam."""
    low, high = np.asarray(model["scaler_min"]), np.asarray(model["scaler_max"])
    scaled = (np.asarray(gps) - low) / (high - low)
    labels = squared_distances(scaled, np.asarray(model["centers"])).argmin(axis=1)
    return np.asarray(model["beams"], dtype=int)[labels]
