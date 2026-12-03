"""Compare six fitted Scenario 34 menu payloads with both RF references as one family."""
import argparse
from pathlib import Path
import numpy as np
from ..round4_inference.signflip import family
from ..run import write_csv
from ..verify_archive import read_rows


def contrasts(path):
    rows=[r for r in read_rows(path) if int(r["scenario"])==34]
    comparisons=[(b,c) for b in range(1,7) for c in ("fixed","selected")]
    counts=np.array([[int(r[f"menu_index_{b}"])-int(r[c]) for b,c in comparisons] for r in rows])
    n=[int(r["n"]) for r in rows]
    output=[]
    for stat in family(n,100*counts,bounds=(-100.,100.)):
        b,c=comparisons[stat["column"]]
        out=dict(bits=b,comparator=c,**stat)
        leave_one=counts[:,stat["column"]].sum()-counts[:,stat["column"]]
        out["delete_pass_min_misses"]=int(leave_one.min())
        out["delete_pass_max_misses"]=int(leave_one.max())
        output.append(out)
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes",type=Path,default=Path(__file__).parent/"results/passes.csv")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    write_csv(args.output,contrasts(args.passes))
