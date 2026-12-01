"""Join frozen challenger traces to sweep minima and reuse their original inference families."""

from pathlib import Path
from tempfile import TemporaryDirectory

from ..all_pairs_review import read_rows
from ..hybrid_challenger import analysis
from ..run import HERE, METHODS, write_csv
from ..acquisition_tracking.tracker import POWER_RATIO


HYBRID = HERE / "hybrid_challenger/results"


def key(row):
    return int(row["scenario"]), int(row["pass_id"]), int(row["id"]), row["encoder"]


def index_traces():
    rows = read_rows(HYBRID / "sweeps.csv")
    traces = {key(r): r for r in rows}
    if len(traces) != len(rows):
        raise ValueError("Duplicate hybrid sweep and encoder")
    return traces


def write_reports(stage, features, traces, guided):
    keys = [(int(r["scenario"]), int(r["pass_id"]), int(r["id"])) for r in features]
    if len(set(keys)) != len(keys) or set(traces) != {(*k, method) for k in keys for method in METHODS}:
        raise ValueError("Different cohort for hybrid, matched and active-power scoring")
    corrected = []
    for (sc, pid, target), r in zip(keys, features, strict=True):
        peak, floor = float(r["peak_power"]), float(r["min_power"]) / 2
        for method in METHODS:
            original = traces[sc, pid, target, method]
            if (float(original["peak_power"]) != peak or
                    float(original["selected_power"]) != float(guided[sc, target, method]["selected_radio_power"])):
                raise ValueError("Different peak or radio power at matched target")
            row = dict(original, peak_power=peak - floor)
            for arm in analysis.ARMS:
                field = arm + "_power"
                selected = float(original[field])
                if selected < 2 * floor or selected > peak or (selected < peak * POWER_RATIO) != int(original[arm + "_miss"]):
                    raise ValueError(f"Invalid original {arm} trace at {sc}/{target}/{method}")
                row[field] = selected - floor
                row[arm + "_miss"] = int(row[field] < row["peak_power"] * POWER_RATIO)
                if row[arm + "_miss"] < int(original[arm + "_miss"]):
                    raise ValueError("Half-minimum subtraction repaired an original miss")
            corrected.append(row)

    with TemporaryDirectory() as work:
        # Repeat the parents' two-comparator, two-endpoint reports on identical clusters and draws.
        work = Path(work)
        raw, changed = work / "raw", work / "half_min"
        for destination, sweep_rows in ((raw, list(traces.values())), (changed, corrected)):
            destination.mkdir()
            analysis.reports(sweep_rows, destination)
        for name in ("summary.csv", "passes.csv", "contrasts.csv"):
            if (raw / name).read_bytes() != (HYBRID / name).read_bytes():
                raise ValueError(f"Could not reproduce original hybrid {name}")
        contrasts = []
        for name, source in (("raw", raw), ("half_min", changed)):
            contrasts.extend(dict(scoring=name, **r) for r in read_rows(source / "contrasts.csv"))
        write_csv(stage / "hybrid_contrasts.csv", contrasts)
        for source_name, result_name in (("summary.csv", "hybrid_policies.csv"), ("passes.csv", "hybrid_passes.csv")):
            output = []
            for old, new in zip(read_rows(raw / source_name), read_rows(changed / source_name), strict=True):
                fields = ("scenario", "encoder", "phase", "sweeps") if source_name == "summary.csv" else (
                    "scenario", "pass_id", "encoder", "phase", "sweeps")
                if any(old[f] != new[f] for f in fields):
                    raise ValueError("Hybrid phase or denominator changed")
                for arm in analysis.ARMS:
                    before, after = (int(r[arm + "_misses"]) for r in (old, new))
                    output.append(dict({f: old[f] for f in fields}, arm=arm, raw_misses=before,
                                       half_min_misses=after, new_misses=after - before, repairs=0,
                                       raw_mean_db=old[arm + "_mean_db"], half_min_mean_db=new[arm + "_mean_db"]))
            write_csv(stage / result_name, output)
