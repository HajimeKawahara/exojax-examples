"""Distinguish fixed information loss from a shift of the fitted gas abundance."""
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from forecast import ROOT
from spectrum_plot import style, BLUE, RED, INK, GREEN, GRAY


def plot():
    style()
    out = Path(os.environ["MCEG_RESULT"])
    width = list(csv.DictReader((ROOT/"width/width.csv").open()))
    phase = {r["case"]:r for r in csv.DictReader((ROOT/"phase/phase.csv").open())}
    keys = [("H2O","H₂O",BLUE),("CO","CO",GREEN),("CH4","CH₄",RED)]
    fig,(a,b,c) = plt.subplots(1,3,layout="constrained",figsize=(12.1,4.4))
    x = np.arange(1,9)
    for ax,prefix in ((a,""),(b,"shape_")):
        for k,label,col in keys:
            vals = [np.array([float(r[prefix+k]) for r in width if int(r["width"])==j]) for j in x]
            ax.fill_between(x,[min(v) for v in vals],[max(v) for v in vals],color=col,alpha=.14)
            ax.plot(x,[np.median(v) for v in vals],marker="o",ms=4,lw=1.8,color=col,label=label)
        ax.set(ylim=(0.,1.06),xticks=x,xlabel="Adjacent columns per bin")
    a.set_ylabel("Fraction of native information")
    a.set_title("Abundance after refitting",fontsize=11)
    a.legend(loc="lower left",ncol=3)
    b.set_title("Fine structure at fixed state",fontsize=11)
    shifts = ["published_edges"]+[f"shift{i}" for i in range(1,10)]
    for k,label,col in keys[1:]:
        v = lambda m:float(phase[m]["delta_no"+k])
        c.axhline(v("native"),color=col,lw=1.6,ls="--")
        c.plot(np.arange(10)/10.,[v(j) for j in shifts],marker="o",ms=4,color=col,label=label)
        c.scatter([0.],[v(shifts[0])],marker="s",s=55,color=col,zorder=3)
    c.set(xlim=(-.06,1.),xticks=np.arange(5)/5.,xlabel="Bin shift (fraction of width)",ylabel="Omission Δχ²")
    c.set_title("Same columns, shifted edges",fontsize=11)
    c.plot([],[],color=GRAY,ls="--",label="Native")
    c.set_ylim(0.,1.27*c.get_ylim()[1])
    c.legend(loc="upper center",ncol=3)
    fig.suptitle("Averaging the same transit",fontsize=15,color=INK,weight="bold")
    fig.savefig(out.with_name("sampling.png"))
    out.write_text(json.dumps(dict(summary="Median and full range over noise variants and detector origins. Right panel uses full nonlinear refits.",
            metrics=dict(phases=dict(value=len(shifts),unit="origins")))))


if __name__=="__main__":
    plot()
