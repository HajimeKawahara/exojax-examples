"""Show the two fixed rivals and their precision requirements."""
import os
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from forecast import read, ROOT
from pairs import PRIMARY, power, required
from spectrum_plot import style, GREEN, INK, GRAY, RED, BLUE


def main():
    out = Path(os.environ["MCEG_RESULT"])
    forecasts = read("isoMeans/fits.npz")
    oracle = json.loads((ROOT/"oracle/power.json").read_text())
    plans = json.loads((ROOT/"repeat/requirements.json").read_text())
    style()
    fig,axs = plt.subplots(2,2,layout="constrained",figsize=(10.8,7.3),height_ratios=[1.,1.12])
    fig.suptitle("Which gas profile?     /     A G395H precision test",x=.055,ha="left",fontsize=16,fontweight="bold")
    names = {"uniform":"Uniform CO","COcap":"CO loss aloft","CH4step":"CH₄ loss aloft",
             "CH4sector":"Rich sector (⅓)","poor":"Poor sector (⅔)"}
    pressure = forecasts["pressure"]
    transition = .2*forecasts["cloud_bar"]
    for i,(gas,pair) in enumerate(PRIMARY.items()):
        ax = axs[0,i]
        for j,k in enumerate(pair):
            index = 2+i
            abundance = 10.**forecasts[k+"_p"][3+index]
            ax.loglog(abundance*forecasts[k+"_f"][index],pressure,color=[INK,BLUE][j],
                      lw=2.4,label=names[k])
            if k=="CH4sector":
                ax.loglog(abundance*forecasts[k+"_other"][index],pressure,color=BLUE,
                          ls="--",lw=2.,label=names["poor"])
        ax.axhline(transition,color=GRAY,lw=1,ls=":")
        ax.set(ylim=(1.e-2,1.e-7),xlim=[(1.e-4,.5),(4.e-9,3.e-5)][i],xlabel="Volume mixing ratio")
        ax.legend(loc="upper right",fontsize=8)
        if not i:
            ax.set_ylabel("Pressure (bar)")
        ax.set_title(["CO    /    uniform or vertically depleted","CH₄    /    vertically depleted or patchy"][i],fontsize=11)
        s = oracle[gas]["-".join(pair)]
        now = s["scenarios"]["correlated"]
        report = plans[gas]["free_levels"]
        test = report["test"]
        n = test["design"]
        x = np.geomspace(1.,2500.,501)
        curve = lambda f:power(report["protected"]/np.sqrt(1./x+f*f),test["size"])
        ax = axs[1,i]
        ax.set_xscale("log")
        ax.axhline(.8,lw=.9,color=GRAY,ls=":")
        ax.plot(x,curve(0.),color=GREEN,lw=2.3,label="Independent noise")
        ax.plot(x,curve(.05),color=RED,ls="--",lw=1.9,label="5% correlated floor")
        ax.scatter(n,test["checks"][str(n)]["power"],s=40,facecolors=GREEN,edgecolors="white",zorder=4)
        ax.annotate(f"{n} visits",(n,.8),xytext=(-8,9),ha="right",textcoords="offset points",
                    fontsize=10,weight="bold",color=GREEN)
        ax.set(xlim=(1.,2500.),ylim=(0.,1.035),xlabel="Equivalent G395H transits")
        ax.set_title(f"One transit at 1% size     /     {100*now['oracle']:.1f}% ideal power",fontsize=10)
        if not i:
            ax.set_ylabel("Power at 0.175% size")
            ax.legend(loc="lower right")
        else:
            ax.legend(loc="upper left")
        assert s["envelope"]<required(.01)
    fig.savefig(out.with_name("limits.png"))
    out.write_text(json.dumps(dict(summary="Fixed profiles and future design at free detector levels. Floor is relative to single-visit noise.",
        metrics={"transition":dict(value=float(transition),unit="bar")})))


if __name__=="__main__":
    main()
