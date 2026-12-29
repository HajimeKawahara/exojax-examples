"""Display the quiet MIRI band and the power to discriminate noise laws."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from diagnose import deleted_blocks
from errors import law
from passbands import Sample
from sampling_plot import BLUE, DARK, INK, RED, SOFT, U, read


def windows(ax):
    prev = read("uMiriRatio","scatter")
    k = "noiseThree-fullppb30"
    with np.load(U/"uWeakRetry/fits.npz") as f:
        y = f[k+"_510_y"]
    colors = [BLUE,"#7a67aa",INK,"#c8933e"]
    for color,name in zip(colors,("full","Eureka","CASCADe","TEATRO")):
        obs = Sample(cut="full",level="none",subset=["MIRI"],miri="" if name=="full" else name,
                     covariance=lambda a,w,s:law(a,w,s,"Three"))
        v = obs.obs["MIRI"]
        w = v.wave
        groups = np.lib.stride_tricks.sliding_window_view(np.arange(len(w)),13)
        d = deleted_blocks(obs.data-obs.observe(y),np.empty((len(w),0)),v.L,groups)
        q = np.array([r.chi2 for r in d])
        x = w[groups].mean(1)
        row = prev[name+"/Three/uWeakRetry/"+k]
        np.testing.assert_allclose([q.min(),q.max()],[row["minimum"],row["maximum"]],atol=1.e-8)
        i, = np.flatnonzero((w>=8.)&(w<=10.))[:1]
        np.testing.assert_allclose(q[i],row["q"],atol=1.e-8)
        main = name=="full"
        ax.plot(x,q,color=color,lw=2.4 if main else 1.3,zorder=3 if main else 2,
                label="Primary" if main else name)
        if main:
            for j,shift in ((q.argmax(),(0,8)),(q.argmin(),(0,-16))):
                ax.scatter(x[j],q[j],s=42,color=BLUE,zorder=4)
                ax.annotate(f"{q[j]:.1f}",(x[j],q[j]),xytext=shift,textcoords="offset points",
                            color=DARK,ha="center",fontsize=9,weight="bold",zorder=5,
                            bbox=dict(boxstyle="round,pad=.08",fc="white",ec="none"))
    ax.axhline(13,color=INK,ls=":",lw=1)
    ax.set_ylim(-3,40.6)
    ax.set_yticks(range(0,41,10))
    ax.set_xlabel("Mean wavelength of 13 channels (µm)",labelpad=8,color=INK)
    ax.set_ylabel("Conditional Q",color=INK,labelpad=6)


def power(ax):
    d = read("uMiriRepeats","power")
    for band,label,color in (("adjacent","6–8 vs 8–10",INK),("short","5–8 vs 10.5–12",RED),
                             ("full","5–8 vs 10.5–13.63",BLUE)):
        a = d[band+"/Three/MIRIFlat"]
        b = d[band+"/MIRIFlat/Three"]
        n = np.array([int(k) for k in a["menu"] if int(k)<=100])
        y = [min(v["menu"][str(k)]["power"] for v in (a,b)) for k in n]
        ax.plot(n,y,color=color,lw=2,marker="o",ms=3,label=label)
        t = max(a["visits"],b["visits"])
        ax.scatter(t,y[list(n).index(t)],color=color,s=64,edgecolor="white",zorder=4)
    ax.axhline(.8,color=INK,ls="--",lw=1)
    ax.set_xscale("log")
    ax.set_xticks([2,5,8,15,30,75,100],labels=[2,5,8,15,30,75,100])
    ax.minorticks_off()
    ax.set_xlabel("Independent new MIRI visits",labelpad=8,color=INK)
    ax.yaxis.set_major_formatter(PercentFormatter(1.))
    ax.set_ylim(0.,1.02)


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    fig,axes = plt.subplots(1,2,figsize=(12,6))
    fig.subplots_adjust(left=.073,right=.975,bottom=.235,top=.675,wspace=.20)
    windows(axes[0])
    power(axes[1])
    for ax,title in zip(axes,("A   ·   Same transit, four reductions","B   ·   Power for two variance models")):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5,colors=INK)
        ax.grid(True,axis="y",color=SOFT,lw=.75)
        ax.set_axisbelow(True)
        ax.legend(frameon=False,loc="lower left",bbox_to_anchor=(0,1.01),ncol=len(ax.lines)-1,
                  fontsize=8.7,handlelength=1.55,borderaxespad=0.,columnspacing=1.25)
        ax.set_title(title,loc="left",fontsize=12,color=DARK,fontweight="bold",pad=29)
    fig.text(.035,.91,"Can repeat observations explain the MIRI residuals?",color=DARK,fontsize=16,weight="bold")
    fig.text(.035,.85,"The primary spectrum has its quietest band next to its noisiest. Longer wavelengths could help test the error model.",color=INK)
    fig.text(.035,.066,"A   Predict overlapping windows at 510 K and 0.03 ppm CH₄. The dotted line gives the expected cost at one fixed location.\n"
             "B   Compare an extra copy of the reported errors with an 80 ppm floor. The lower power of the two 1% tests is shown for each design.",
             color=INK,fontsize=9.2)
    fig.savefig(out.with_name("dispersion.png"),dpi=155)
    out.write_text(json.dumps(dict(summary="MIRI conditional costs and independent visit designs. Recover the recorded maxima, minima and fixed interval for all four reductions.")))
