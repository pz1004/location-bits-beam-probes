"""Fit a fine GPS partition separately from the transmitted index into a beam menu."""

import numpy as np

SIZES = (16, 32, 64)
MIN_LEAF = 5


def split_rule(points, indices):
    """Split the widest scaled coordinate at the valid gap nearest the median rank."""
    subset = points[indices]
    for axis in np.argsort(-np.ptp(subset, axis=0), kind="stable"):
        sorted_axis = np.sort(subset[:, axis])
        rank = np.flatnonzero(np.diff(sorted_axis) > 0) + 1
        rank = rank[(rank >= MIN_LEAF) & (rank <= len(indices) - MIN_LEAF)]
        if rank.size:
            i = rank[np.abs(2 * rank - len(indices)).argmin()]
            # Comparing to the first value in the upper bin avoids float midpoint ties.
            return int(axis), float(sorted_axis[i])
    return None


def fit_partitions(gps):
    """Balanced training-only partitions. Omit unattainable resolutions."""
    lower, span = gps.min(axis=0), np.ptp(gps, axis=0)
    if (span <= 0).any():
        raise ValueError("Degenerate GPS range")
    points = (gps - lower) / span
    leaves = {0: np.arange(len(gps))}
    rules, models = [], {}
    for count in range(1, max(SIZES) + 1):
        if count in SIZES:
            models[count] = dict(lower=lower.tolist(), span=span.tolist(), rules=rules.copy(),
                                 leaves=sorted(leaves), min_size=min(map(len, leaves.values())))
        if count == max(SIZES):
            break
        for node in sorted(leaves, key=lambda i: (-len(leaves[i]), i)):
            ix = leaves[node]
            rule = split_rule(points, ix)
            if rule is not None:
                axis, cut = rule
                left = points[ix, axis] < cut
                # Node identifiers refer to split creation order (not heap coordinates).
                lo, hi = 2 * count - 1, 2 * count
                del leaves[node]
                leaves[lo], leaves[hi] = ix[left], ix[~left]
                rules.append((node, axis, cut, lo, hi))
                break
        else:
            break
    return models


def assign(gps, model):
    points = (gps - model["lower"]) / model["span"]
    nodes = np.zeros(len(gps), dtype=int)
    for node, axis, cut, lo, hi in model["rules"]:
        mask = nodes == node
        nodes[mask] = np.where(points[mask, axis] < cut, lo, hi)
    return np.searchsorted(model["leaves"], nodes)


def menu_maps(train_labels, covered, size):
    """Greedy facility location for each budget; nested menus with deterministic ties."""
    counts = np.zeros((size, covered.shape[1]), dtype=int)
    np.add.at(counts, train_labels, covered)
    best_hits = np.zeros(size, dtype=int)
    chosen = []
    maps = {}
    for n in range(1, covered.shape[1]+1):
        gains = (np.maximum(counts, best_hits[:, None]) - best_hits[:, None]).sum(axis=0)
        gains[chosen] = -1
        beam = int(gains.argmax())
        chosen.append(beam)
        best_hits = np.maximum(best_hits, counts[:, beam])
        if n & (n-1) == 0:
            ordered = np.sort(chosen)
            maps[n.bit_length()-1] = dict(menu=ordered.tolist(),
                                         cell_beams=ordered[counts[:, ordered].argmax(axis=1)].tolist())
    return maps


def fit_menu(gps, covered, passes):
    blocks = np.array_split(np.unique(passes), 4)
    validation = []
    for fold, block in enumerate(blocks[1:], 1):
        train = passes < block[0]
        val = np.isin(passes, block)
        models = fit_partitions(gps[train])
        for size, model in models.items():
            assert model["min_size"] >= MIN_LEAF
            valid_labels = assign(gps[val], model)
            maps = menu_maps(assign(gps[train], model), covered[train], size)
            for b, assignment in maps.items():
                beams = np.array(assignment["cell_beams"])[valid_labels]
                failures = int((~covered[val][np.arange(len(valid_labels)), beams]).sum())
                validation.append(dict(fold=fold, first_pass=int(block[0]), last_pass=int(block[-1]),
                                       size=size, bits=b, min_leaf=model["min_size"], n=len(beams),
                                       misses=failures))
    partitions = fit_partitions(gps)
    selected, maps = {}, {}
    for b in range(7):
        totals = {}
        for size in partitions:
            rows = [r for r in validation if r["size"] == size and r["bits"] == b]
            if len(rows) == 3:
                totals[size] = sum(r["misses"] for r in rows)
        selected[b] = min(totals, key=lambda size: (totals[size], size))
    for size in sorted(set(selected.values())):
        maps[size] = menu_maps(assign(gps, partitions[size]), covered, size)
    return {b: (partitions[size], maps[size][b]) for b, size in selected.items()}, validation
