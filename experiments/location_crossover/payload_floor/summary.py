"""Reconcile encoder payloads and compute equal-recording differences on common gated sweeps."""
import argparse
from pathlib import Path
import numpy as np
from baselines.location_bits import DEFAULT_DATA
from ..acquisition_tracking.cohorts import load_cohort
from ..acquisition_tracking.tracker import POWER_RATIO
from ..transfer_32_33.clock_check import DEFAULT_DATA as NATIVE
from ..run import HERE,write_csv
from ..verify_archive import read_rows

DATA=Path(__file__).parent/"results"


def calculate(position,native,source):
    actions=read_rows(source/"actions.csv")
    all_rf=read_rows(HERE/"radio_selection/results/score/sweeps.csv")
    output=[]
    for s in (2,3,4,5,6,7,8,34):
        fit,test=(load_cohort(s, side, position, native) for side in ("fit","test"))
        aa=[r for r in actions if int(r["scenario"])==s]
        rr=[r for r in all_rf if int(r["scenario"])==s]
        expected=list(zip(test.ids,test.passes))
        for rows in (aa,rr):
            assert [(int(r["id"]),int(r["pass_id"])) for r in rows]==expected
        peak=test.power.max(axis=1)
        floor=fit.power.min(axis=1).mean()
        radio=np.array([int(r["selected_radio_missed"]) for r in rr])
        threshold=peak*POWER_RATIO
        for gate in (0,6,10):
            keep=np.ones(len(test.ids),bool) if not gate else peak>=floor*10**(gate/10)
            for b in range(7):
                beams=np.array([int(r[f"menu_index_{b}"]) for r in aa])
                misses=(test.power[np.arange(len(beams)),beams] < threshold)[keep]
                output.append(dict(scenario=s,gate=gate,bits=b,n=int(keep.sum()),
                                   passes=len(set(test.passes[keep])),selected=int(radio[keep].sum()),
                                   menu_index=int(misses.sum())))
    return output


def summarize(rows):
    result=[]
    for gate in (0,6,10):
        for bits in range(7):
            candidates=[r for r in rows if r["bits"]==bits and r["gate"]==gate]
            for sample in ("all_positive", "100_sweeps_8_passes"):
                keep=[r for r in candidates if r["n"]>0 and (
                    sample=="all_positive" or r["n"]>=100 and r["passes"]>=8)]
                if not keep:
                    continue
                delta=np.mean([(r["menu_index"]-r["selected"])/r["n"] for r in keep])*100
                result.append(dict(gate=gate,bits=bits,eligibility=sample,recordings=len(keep),
                                   delta_pp=delta,scenarios=" ".join(str(r["scenario"]) for r in keep)))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=DATA)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--position-data",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--native-data",type=Path,default=NATIVE)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    records=calculate(args.position_data,args.native_data,args.source)
    write_csv(args.output/"gates.csv",records)
    write_csv(args.output/"pooled.csv",summarize(records))
