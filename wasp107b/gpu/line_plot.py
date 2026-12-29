"""Show line shifts in the contrasts left after observing the 528 selected means."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from spectrum_plot import style, INK, BLUE, GREEN, RED, GRAY


def run():
    out = Path(os.environ["MCEG_RESULT"])
    data = json.loads((out.parent.parent/"lineCheck/lines.json").read_text())
    style()
    fig = plt.figure(figsize=(11.8,6.6),layout="constrained")
    gs = fig.add_gridspec(3,2,width_ratios=[1.35,1.])
    x = np.arange(-25,26)
    for i,(k,title) in enumerate((("H2O","H₂O"),("CO","CO"),("CH4","CH₄"))):
        ax = fig.add_subplot(gs[i,0])
        r = data["matched"]["gas"][k]
        ax.axhline(0.,lw=.9,color=GRAY)
        ax.axvline(0.,lw=.9,color=GRAY,ls=":")
        ax.plot(x,r["scan"],color=BLUE,lw=1.8,label="Measured")
        ax.plot(x,r["forecast"],color=RED,lw=1.7,ls="--",label="Expected")
        ax.scatter([0.],[r["z"]],color=BLUE,s=26,zorder=3)
        ax.set_title(title+f"     {r['z']:+.2f} at the predicted position",fontsize=11)
        if i==0:
            ax.legend(ncol=1,loc="upper right")
        if i==2:
            ax.set_xlabel("Template displacement (detector columns)")
        ax.set_ylabel("Signed score")
        ax.set(ylim=(-4.,6.),xlim=(-25.,25.),yticks=np.arange(-4,7,2))
    ax = fig.add_subplot(gs[:,1])
    groups = {"matched":"All matched columns","strict":"≥99% coverage","outside_guard":"Guard removed",
              "formal":"Formal errors","broad":"10% larger errors","doubled":"2× state uncertainty",
              "extra_modes":"Extra atmospheric modes","reshaped":"Re-optimized omission",
              "no_constraint":"Free state derivatives"}
    ax.axvline(0.,color=GRAY,lw=1.)
    ax.axvline(1.,color=RED,ls="--",lw=1.6)
    for i,(k,label) in enumerate(groups.items()):
        r = data[k]["gas"]["H2O"]
        ax.errorbar(r["amplitude"],-i,xerr=r["sd"],fmt="o",capsize=3,color=GREEN if i else BLUE)
    ax.set_yticks(-np.arange(len(groups)),labels=list(groups.values()))
    ax.set_title("H₂O amplitude after removing all 528 means",fontsize=11)
    ax.set_xlabel("Relative to the predicted line pattern (±1 local s.d.)")
    ax.set(xlim=(-.45,2.25),ylim=(-8.6,.65))
    fig.suptitle("Structure lost in wavelength averaging",fontsize=15,fontweight="bold",color=INK)
    fig.savefig(out.with_name("lines.png"))
    z = data["matched"]["gas"]["H2O"]["z"]
    tests = (51+len(data)-1)*5
    out.write_text(json.dumps(dict(summary="Line shapes in the mean-preserving contrasts. Tail bound covers the displayed analysis family only.",
        metrics=dict(tail=dict(value=2.*tests*ndtr(-z),unit="Bonferroni probability"),
                     tests=dict(value=tests,unit="templates")))))


if __name__=="__main__":
    run()
