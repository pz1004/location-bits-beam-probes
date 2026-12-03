"""Plot measured misses and hindsight floors by payload on the original test sweeps."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

DATA=Path(__file__).parent/"results"
NEURAL = DATA.parents[1] / "scenario34_class_menu/results/summary.csv"
STYLES={
    "quantile": ("Quantile segments","#005D62","s","white","-"),
    "optimized": ("Optimized segments","#9D482D","o","white","-"),
    "cells": ("2-D cell index","#1E6394","^","white","-"),
    "menu_index": ("Geographic menu","#7B3689","D","#7B3689","-"),
    "floor1": ("Oracle, 1 probe","#272727","x",None,"--"),
    "floor2": ("Oracle, 2 probes","#787878","+",None,"-."),
}


def plot(source, output, preview, neural_summary=NEURAL):
    with (source/"results.csv").open() as f:
        results=list(csv.DictReader(f))
    with (source/"floors.csv").open() as f:
        floors=list(csv.DictReader(f))
    with neural_summary.open() as f:
        neural = list(csv.DictReader(f))
    plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","pdf.fonttype":42,
                         "font.size":8.5,"axes.linewidth":0.6,"xtick.major.width":.55,
                         "ytick.major.width":.55})
    fig,axes=plt.subplots(4,2,figsize=(4.78,5.8),sharex=True)
    fig.subplots_adjust(left=.12,right=.98,top=.90,bottom=.125,wspace=.22,hspace=.50)
    for ax,s in zip(axes.flat,(2,3,4,5,6,7,8,34),strict=True):
        rows=[r for r in results if int(r["scenario"])==s]
        E={int(r["q"]):int(r["floor"]) for r in floors if int(r["scenario"])==s}
        ax.set_title(f"Scenario {s}   ($n$ = {int(rows[0]['n'])})",loc="left",fontsize=8.5,pad=2)
        for key,(label,color,marker,fill,line) in STYLES.items():
            if key.startswith("floor"):
                k=int(key[-1])
                v=[E[min(64, k*2**b)] for b in range(7)]
            else:
                v=[int(r["misses"]) for r in sorted(rows,key=lambda r:int(r["bits"])) if r["encoder"]==key]
            ax.plot(range(len(v)),v,label=label,color=color,marker=marker,ms=3.7,mew=.7,
                    markerfacecolor=fill,linestyle=line,lw=.75)
        for key,label,linestyle in (("fixed","RF-only fixed pair",(0,(5,2))),
                                    ("selected","Validation-selected RF",(0,(1,1.5)))):
            ax.axhline(int(rows[0][key]),color=".25",ls=linestyle,lw=.9,label=label,zorder=0)
        if s == 34:
            budgets = sorted((int(r["bits"]), int(r["misses"])) for r in neural
                             if r["policy"].startswith("bits_"))
            identity, = (r for r in neural if r["policy"] == "identity")
            if [b for b, _ in budgets] != list(range(1, 7)) or any(
                r["n"] != rows[0]["n"] for r in neural
            ):
                raise ValueError("Neural curve and payload archive must use the same cohort")
            bits, misses = zip(*budgets)
            remap, = ax.plot(bits, misses, color="#344f22", ls=(0, (2, 1)), lw=1,
                             marker="v", ms=4, mfc="white", mew=.8,
                             label="Neural-class menu")
            prediction, = ax.plot(int(identity["bits"]), int(identity["misses"]),
                                  color="#161616", marker="*", ms=7.1,
                                  markeredgewidth=.6, ls="none", label="Neural beam ID")
        ax.set_xticks(range(7))
        ax.set_xlim(-.13,6.14)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3,integer=True,min_n_ticks=2))
        ax.margins(y=.09)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(length=2,pad=1.6)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    # Row-major reading order with adjacent signatures.
    idx=[0,4,1,5,2,6,3,7]
    fig.legend([handles[i] for i in idx],[labels[i] for i in idx],loc="upper center",ncol=4,
               handlelength=1.45,handletextpad=.3,columnspacing=.6,frameon=False,fontsize=7.8,
               bbox_to_anchor=(.52,1.0),borderaxespad=.25)
    fig.text(.012,.5,"Held-out 3 dB misses (sweeps)",rotation=90,va="center")
    fig.text(.55,.070,"Transmitted payload (bits)",ha="center")
    fig.legend(handles=[remap, prediction], title="Scenario 34 only",
               loc="lower center", ncol=2, frameon=False, fontsize=8, title_fontsize=8,
               bbox_to_anchor=(.54, 0), borderaxespad=0, labelspacing=.15,
               handletextpad=.45, columnspacing=1.2)
    fig.savefig(output,metadata={"CreationDate":None,"ModDate":None})
    if preview:
        fig.savefig(preview,dpi=175)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=DATA)
    parser.add_argument("--neural-summary",type=Path,default=NEURAL)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--preview",type=Path)
    args=parser.parse_args()
    plot(args.source,args.output,args.preview,args.neural_summary)
