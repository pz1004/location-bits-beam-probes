"""Retrospective compression of the frozen Scenario 34 neural classes into a beam menu."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from baselines.location_bits import DEFAULT_DATA
from .. import scenario34_inputs as inputs
from ..run import HERE, write_csv
from ..scenario34_freeze import DEFAULT_OUTPUT, restrict_fit_power_reads, verify_commitment
from ..scenario34_gap import FREEZE_SHA
from ..transfer_32_33.clock_check import DEFAULT_DATA as NATIVE
from ..transfer_32_33.replay import digest, store_json
from ..verify_archive import read_rows
from ..payload_floor.menu import menu_maps

LOCAL = Path(__file__).parent
NEURAL = HERE/"full_coordinate_s34/results"
BUDGETS = (1, 2, 3, 4, 5, 6)
KEY = ("id","pass_id","gps_id","lag_us")


def freeze(repo, native, stage):
    import torch
    from .. import gps_model
    from ..full_coordinate_s34 import replay as original_replay
    previous = verify_commitment(native, DEFAULT_OUTPUT, FREEZE_SHA)
    reference = json.loads((NEURAL/"freeze.json").read_text())
    if (np.__version__ != reference["numpy"] or torch.__version__ != reference["torch"]
        or digest(Path(original_replay.__file__)) != reference["replay_sha256"]
        or digest(Path(gps_model.__file__)) != reference["training_code_sha256"]
        or digest(NEURAL/"actions.csv") != reference["action_sha256"]):
        raise ValueError("Use the original model code, software versions and action archive")
    windows, _ = inputs.gps_windows(native)
    training = [r for r in windows if r["pass_id"] in inputs.FIT_PASS_IDS]
    test = [r for r in windows if r["pass_id"] in inputs.TEST_PASS_IDS]
    opened = restrict_fit_power_reads(native, training)
    rows, power, _ = inputs.audit_and_load(native, training,"fit")
    from hashlib import sha256
    if (len(opened) != len(training) or sha256(power.astype("<f8").tobytes()).hexdigest()
            != previous["training_complete_power_sha256_float64_le"]):
        raise ValueError("Development RF differs from the original freeze")
    ps = np.array([r["pass_id"] for r in rows])
    fit, val = [np.flatnonzero(np.isin(ps,reference[k])) for k in ("fit_pass_ids","validation_pass_ids")]
    gps = np.array([r["gps"] for r in rows+test])
    labels = power.argmax(axis=1)
    classes, settings = gps_model.fit_predict(repo/"train_test_func.py", gps, fit, val, np.arange(len(gps)),
                                              labels[fit], labels[val], reference["model"]["seed"])
    if settings != reference["model"]:
        raise ValueError("Neural checkpoint differs")
    train_class, test_class = np.split(classes,[len(rows)])
    actions=[]
    for r, beam, old in zip(test,test_class,read_rows(NEURAL/"actions.csv"),strict=True):
        if any(r[k]!=int(old[k]) for k in KEY) or beam != int(old["beam"]):
            raise ValueError("Predicted classes differ from the original neural archive")
        actions.append({**{k:r[k] for k in KEY}, "identity":int(beam)})
    covered = power >= power.max(axis=1,keepdims=True)*10**(-.3)
    assignments = menu_maps(train_class, covered, 64)
    sizes = np.bincount(train_class,minlength=64)
    totals = covered.sum(axis=0)
    for b in BUDGETS:
        item=assignments[b]
        menu=np.array(item["menu"])
        fallback=int(menu[totals[menu].argmax()])
        mapping=np.where(sizes>0,item["cell_beams"],fallback)
        item.update(cell_beams=mapping.tolist(),unseen_fallback=fallback)
        for a, beam in zip(actions,mapping[test_class],strict=True):
            a[f"bits_{b}"]=int(beam)
    train_predictions=[{**{k:r[k] for k in KEY},"predicted_class":int(c)}
                       for r,c in zip(rows,train_class,strict=True)]
    write_csv(stage/"training_predictions.csv",train_predictions)
    write_csv(stage/"actions.csv",actions)
    store_json(stage/"freeze.json",dict(status="Retrospective training-only remap",training_sweeps=len(rows),
             eligible=len(actions),checkpoint=settings,training_class_sizes=sizes.tolist(),
             native_neural_freeze_sha256=digest(NEURAL/"freeze.json"),protocol_sha256=digest(LOCAL/"protocol.json"),
             replay_sha256=digest(Path(__file__)),menu_algorithm_sha256=digest(HERE/"payload_floor/menu.py"),
             training_predictions_sha256=digest(stage/"training_predictions.csv"),actions_sha256=digest(stage/"actions.csv"),
             menus={b:assignments[b] for b in BUDGETS}))
    (stage/"freeze.sha256").write_text(digest(stage/"freeze.json")+"\n")


def score(native,stage,expected):
    lock=stage/"freeze.json"
    freeze_record=json.loads(lock.read_text())
    if digest(lock)!=expected or digest(stage/"actions.csv")!=freeze_record["actions_sha256"]:
        raise ValueError("Remap or test commands changed before scoring")
    windows,_=inputs.gps_windows(native)
    test=[r for r in windows if r["pass_id"] in inputs.TEST_PASS_IDS]
    rows,power,_=inputs.audit_and_load(native,test,"test",freeze_path=lock,freeze_sha256=expected)
    from hashlib import sha256
    old=json.loads((DEFAULT_OUTPUT/"score/results.json").read_text())
    if sha256(power.astype("<f8").tobytes()).hexdigest()!=old["scored_powers_sha256_float64_le"]:
        raise ValueError("Unexpected held-out RF hash")
    act={int(r["id"]):r for r in read_rows(stage/"actions.csv")}
    rf={int(r["id"]):r for r in read_rows(HERE/"radio_selection/results/score/sweeps.csv") if r["scenario"]=="34"}
    records=[]
    names=["identity",*(f"bits_{b}" for b in BUDGETS)]
    for row,p,nn in zip(rows,power,read_rows(NEURAL/"sweeps.csv"),strict=True):
        i=row["id"]; a=act[i]; radio=rf[i]
        if any(row[k]!=int(a[k]) or row[k]!=int(nn[k]) for k in KEY) or row["pass_id"]!=int(radio["pass_id"]):
            raise ValueError("Sweep, pass or GPS mismatch")
        threshold=p.max()*10**(-.3)
        misses={k:int(p[int(a[k])]<threshold) for k in names}
        if int(nn["neural"])!=misses["identity"]:
            raise ValueError("Original neural misses differ")
        for prefix,k,m in (("radio","fixed","radio_missed"),("selected","selected","selected_radio_missed")):
            misses[k]=int(max(p[int(radio[prefix+"_1"])],p[int(radio[prefix+"_2"])])<threshold)
            assert misses[k]==int(radio[m])
        records.append({**{k:row[k] for k in KEY},**misses})
    write_csv(stage/"sweeps.csv",records)
    columns=names+["fixed","selected"]
    passes=[]
    for pid in inputs.TEST_PASS_IDS:
        block=[r for r in records if r["pass_id"]==pid]
        passes.append(dict(pass_id=pid,n=len(block),**{k:sum(r[k] for r in block) for k in columns}))
    write_csv(stage/"passes.csv",passes)
    summary=[]
    for m in names:
        by=np.array([r[m] for r in passes])
        results=dict(policy=m,bits=6 if m=="identity" else int(m.split("_")[1]),n=len(records),
                     passes=len(passes),misses=int(by.sum()))
        for cmp in ("identity","fixed","selected"):
            d=by-np.array([r[cmp] for r in passes])
            results.update({cmp+"_wins":int((d<0).sum()),cmp+"_ties":int((d==0).sum()),cmp+"_losses":int((d>0).sum())})
        summary.append(results)
    write_csv(stage/"summary.csv",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=DEFAULT_DATA.parent)
    parser.add_argument("--native-data",type=Path,default=NATIVE)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fit-only",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.fit_only:
        freeze(args.repo,args.native_data,args.output)
    else:
        if args.output.exists():
            raise FileExistsError("Choose a new output directory")
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as d:
            stage=Path(d)/"result"
            stage.mkdir()
            subprocess.run([sys.executable,"-m",__spec__.name,"--repo",str(args.repo),"--native-data",
                            str(args.native_data),"--output",str(stage),"--fit-only"],check=True)
            score(args.native_data,stage,(stage/"freeze.sha256").read_text().strip())
            stage.rename(args.output)
