"""Verify the revised study offline, or refit all retrospective policies from the pinned releases."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import reproduce
from ..round4_inference import calibration, report
from ..run import HERE, write_csv
from ..snr_endpoint.verify import verify as verify_endpoint

BASE = HERE / "revision_audit"
ROOT = HERE.parents[1]
PKG = "experiments.location_crossover."


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equal(a, b, label):
    if a != b:
        raise ValueError(f"Mismatch in {label}: {a} vs. {b}")


def verify_manifest():
    manifest = json.loads((BASE / "result_sha256.json").read_text())
    for file, expected in manifest.items():
        equal(digest(HERE / file), expected, file)
    print(f"Verified {len(manifest)} pinned archives and freeze records.", flush=True)


def payload_archive(folder):
    passes = rows(folder / "passes.csv")
    floors = {
        (row["scenario"], int(row["q"])): int(row["floor"])
        for row in rows(folder / "floors.csv")
    }
    totals = {}
    for r in rows(folder / "results.csv"):
        sc, b, name = r["scenario"], int(r["bits"]), r["encoder"]
        group = [t for t in passes if t["scenario"] == sc]
        totals[sc, b, name] = int(r["misses"])
        equal(len(group), int(r["passes"]), "payload pass count")
        for k in ("n", "fixed", "selected"):
            equal(sum(int(t[k]) for t in group), int(r[k]), "common cohort pass total")
        equal(
            sum(int(t[f"{name}_{b}"]) for t in group),
            int(r["misses"]),
            "payload miss total",
        )
        equal(floors[sc, 2**b], int(r["oracle"]), "oracle witness count")
        if int(r["misses"]) < int(r["oracle"]):
            raise ValueError("Encoder beats the claimed oracle")
    for r in rows(folder / "decomposition.csv"):
        parts = [int(r[k]) for k in ("oracle", "menu_shortfall", "wrong_choices")]
        equal(
            sum(parts), totals[r["scenario"], 2, r["encoder"]], "two-bit decomposition"
        )
        if min(parts) < 0:
            raise ValueError("Negative decomposition count")
    equal(len(totals), 8 * 7 * 4, "recording, payload, encoder cells")


def class_menu(folder):
    original = HERE / "scenario34_class_menu"
    freeze = json.loads((folder / "freeze.json").read_text())
    equal(
        digest(folder / "freeze.json"),
        (folder / "freeze.sha256").read_text().strip(),
        "neural class menu freeze",
    )
    for path, name in [
        (folder / "actions.csv", "actions"),
        (folder / "training_predictions.csv", "training_predictions"),
        (original / "protocol.json", "protocol"),
        (original / "replay.py", "replay"),
        (HERE / "payload_floor/menu.py", "menu_algorithm"),
        (HERE / "full_coordinate_s34/results/freeze.json", "native_neural_freeze"),
    ]:
        equal(digest(path), freeze[name + "_sha256"], name)
    actions = rows(folder / "actions.csv")
    observed = rows(folder / "sweeps.csv")
    passes = rows(folder / "passes.csv")
    ids = [int(r["id"]) for r in observed]
    equal(len(set(ids)), 810, "unique scored IDs")
    equal(
        set(ids),
        {
            int(x["id"])
            for x in rows(HERE / "scenario34_results/score/target_outcomes.csv")
        },
        "blind cohort",
    )
    equal(len({int(x["id"]) for x in actions}), 814, "unique GPS commands")
    for b in range(1, 7):
        model = freeze["menus"][str(b)]
        mapping = model["cell_beams"]
        if len(set(mapping)) > 2**b or set(mapping) - set(model["menu"]):
            raise ValueError("Invalid compressed neural menu")
        for row in actions:
            equal(
                int(row[f"bits_{b}"]),
                mapping[int(row["identity"])],
                f"class command at {row['id']}",
            )
    for summary in rows(folder / "summary.csv"):
        name = summary["policy"]
        observed_total = 0
        wins = {k: [0, 0, 0] for k in ("identity", "fixed", "selected")}
        for p in passes:
            block = [x for x in observed if x["pass_id"] == p["pass_id"]]
            equal(len(block), int(p["n"]), "size by pass")
            val = sum(int(x[name]) for x in block)
            equal(val, int(p[name]), "misses by pass")
            observed_total += val
            for cmp, tally in wins.items():
                ref = sum(int(x[cmp]) for x in block)
                equal(ref, int(p[cmp]), "reference by pass")
                tally[int(val >= ref) + int(val > ref)] += 1
        equal(observed_total, int(summary["misses"]), "neural menu total")
        for cmp, counts in wins.items():
            equal(
                counts,
                [int(summary[f"{cmp}_{k}"]) for k in ("wins", "ties", "losses")],
                "pass signs",
            )


def inference(folder, menus, endpoints):
    folder.mkdir(parents=True, exist_ok=True)
    passes = rows(menus / "menu_passes.csv")
    ep = rows(endpoints / "passes.csv")
    table, meta = report.menu_families(passes)
    for file, data in [
        ("menu_intervals", table),
        ("menu_pooled", meta),
        ("budget_intervals", report.fixed_families()),
        ("endpoint_intervals", report.endpoint_families(ep)),
        ("stateless_pooled", report.pooled_stateless(ep)),
    ]:
        write_csv(folder / (file + ".csv"), data)
    (folder / "calibration.json").write_text(
        json.dumps(calibration.run(), indent=2) + "\n"
    )
    for p in folder.iterdir():
        reproduce.compare_files(p, HERE / "round4_inference/results" / p.name)


def run(module, *args, python=None):
    env = os.environ.copy()
    if python:
        # The published neural baseline requires a separate NumPy/Torch environment.
        env.pop("PYTHONPATH", None)
    cmd = [str(python or sys.executable), "-m", PKG + module, *(str(x) for x in args)]
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)


def refit(work, position, native, neural, figures):
    payload = work / "payload"
    menu = work / "menu"
    endpoints = work / "endpoint"
    nn = work / "neural"
    run(
        "round4_inference.menu",
        "--position-data",
        position,
        "--transfer-data",
        native,
        "--output",
        menu,
    )
    for p in menu.iterdir():
        reproduce.compare_files(p, HERE / "round4_inference/results" / p.name)
    run(
        "payload_floor.replay",
        "--position-data",
        position,
        "--native-data",
        native,
        "--output",
        payload,
    )
    reproduce.compare_files(payload, HERE / "payload_floor/results")
    run(
        "snr_endpoint.replay",
        "--position-data",
        position,
        "--transfer-data",
        native,
        "--output",
        endpoints,
        "--menu-actions",
        menu / "menu_sweeps.csv",
        "--extra-actions",
        payload / "actions.csv",
    )
    run(
        "snr_endpoint.transfer_geometry",
        "--transfer-data",
        native,
        "--output",
        endpoints / "transfer_geometry.csv",
    )
    run(
        "snr_endpoint.menu_endpoints",
        "--position-data",
        position,
        "--transfer-data",
        native,
        "--output",
        endpoints,
    )
    run(
        "snr_endpoint.primary_table",
        "--archive",
        endpoints,
        "--endpoint-intervals",
        HERE / "round4_inference/results/endpoint_intervals.csv",
        "--output",
        endpoints / "primary_endpoints.csv",
    )
    reproduce.compare_files(endpoints, HERE / "snr_endpoint/results")
    verify_endpoint(endpoints)
    run(
        "scenario34_class_menu.replay",
        "--repo",
        position.parent,
        "--native-data",
        native,
        "--output",
        nn,
        python=neural,
    )
    reproduce.compare_files(nn, HERE / "scenario34_class_menu/results")
    class_menu(nn)
    run("revision_audit.reviewer_checks", "--position-data", position, "--native-data", native)
    run("adjacent_tracker.replay", "--position-data", position, "--native-data", native)
    if figures:
        figures.mkdir(exist_ok=False, parents=True)
        run("revision_audit.receiver_timeline", figures / "receiver_timeline.pdf")
        run(
            "payload_floor.plot",
            "--source",
            payload,
            "--neural-summary",
            nn / "summary.csv",
            "--output",
            figures / "payload_floor.pdf",
        )
        run("round4_inference.plot", figures / "guided_signflip.pdf")
        run(
            "recording_selectivity.plot",
            "--output",
            figures / "beam_profile_effects.pdf",
        )
        run(
            "guided_probes.plot_mapping", "--output", figures / "scenario3_pair_map.pdf"
        )
        run(
            "snr_endpoint.figures",
            "--output",
            figures,
            "--position-data",
            position,
            "--transfer-data",
            native,
        )
    return menu, endpoints


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--refit",
        nargs=2,
        type=Path,
        metavar=("POSITION_DIR", "NATIVE_DIR"),
        help="Refit revised policies and score original sweeps in temporary directories.",
    )
    p.add_argument(
        "--neural-python",
        type=Path,
        help="Python 3.11 with NumPy 1.26.4 and torch 2.0.1+cpu. Required for --refit.",
    )
    p.add_argument(
        "--figures",
        type=Path,
        help="With --refit, render main-text figures to a new directory.",
    )
    args = p.parse_args()
    if bool(args.refit) != bool(args.neural_python) or (
        args.figures and not args.refit
    ):
        p.error(
            "--refit and --neural-python must be supplied together; --figures requires --refit"
        )
    verify_manifest()
    run("adjacent_tracker.replay", "--archive-only")
    payload_archive(HERE / "payload_floor/results")
    with TemporaryDirectory(prefix="beam-revision-") as directory:
        scratch = Path(directory)
        legacy = scratch / "original"
        legacy.mkdir()
        reproduce.archive_checks(legacy)
        menu = HERE / "round4_inference/results"
        ep = HERE / "snr_endpoint/results"
        verify_endpoint(ep)
        class_menu(HERE / "scenario34_class_menu/results")
        if args.refit:
            pos, native = (p.resolve() for p in args.refit)
            # Retain the venv interpreter path (resolving symlinks may change sys.prefix).
            menu, ep = refit(
                scratch,
                pos,
                native,
                args.neural_python.absolute(),
                args.figures.absolute() if args.figures else None,
            )
        inference(scratch / "inference", menu, ep)
        # Regenerate the combined primary-endpoint table again from the independently
        # recomputed interval archive, including the no-raw-data mode.
        run(
            "snr_endpoint.primary_table",
            "--archive",
            ep,
            "--endpoint-intervals",
            scratch / "inference/endpoint_intervals.csv",
            "--output",
            scratch / "primary_endpoints.csv",
        )
        reproduce.compare_files(
            scratch / "primary_endpoints.csv",
            HERE / "snr_endpoint/results/primary_endpoints.csv",
        )
    print(
        "Verified original freezes and revised payload, tracker, endpoint, neural-menu and inference archives."
    )


if __name__ == "__main__":
    main()
