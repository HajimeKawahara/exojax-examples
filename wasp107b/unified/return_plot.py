"""Compare repeatability with the weak methane abundance forecasts."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.stats import norm

from sampling_plot import read, setup, DARK, INK, BLUE, RED, SOFT


def run():
    out = Path(os.environ["MCEG_RESULT"])
    data = read("uReturn","return")
    repeat = data["tests"]["all1.0"]
    pairs = read("uRobustWeak","pairs")
    p = next(iter(pairs.values()))
    assert p["law"]=="Three" and p["contrast"]==30.
    fixed = p["fit"]["tests"]
    family = read("uWeakAgain","repeats")["all"]
    cols = [("Repeated deficit",repeat["plan"],RED,"-"),
            ("Fixed spectra   ·   native",fixed["columns"],BLUE,"-"),
            ("Fixed spectra   ·   means",fixed["bin_only"],BLUE,"--"),
            ("Variable backgrounds   ·   native",family["native"]["worst"],DARK,"-"),
            ("Variable backgrounds   ·   means",family["means"]["worst"],DARK,"--")]
    plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","axes.labelcolor":INK})
    fig,(a,b) = plt.subplots(1,2,figsize=(12,5.65),gridspec_kw={"width_ratios":[1.,1.35]})
    fig.subplots_adjust(left=.107,right=.965,bottom=.27,top=.756,wspace=.29)
    title = dict(loc="left",pad=15,fontsize=12,color=DARK,fontweight="bold")
    a.set_title("A   ·   Native methane measurement",**title)
    b.set_title("B   ·   Power of a new G395H experiment",**title)
    setup(a,6)
    a.set_xlim(-4.1,2.4)
    a.set_yticks(range(6),["0.93 ppm","0.72","0.10","0.03","No CH₄","Observed"])
    a.set_xlabel("Line score in nominal noise units",labelpad=9)
    a.axhspan(4.55,5.45,color="#fdf0e6")
    a.axvline(0.,lw=.9,color=INK)
    for j,(r,(l,h)) in enumerate(sorted(data["predictions"].items(),key=lambda t:-float(t[0]))):
        a.plot([l,h],[j,j],lw=7,color=BLUE,solid_capstyle="round")
    a.axvline(data["score"],lw=1.,ls=":",color=RED)
    a.errorbar(data["score"],5,xerr=max(data["sd"].values()),fmt="o",color=RED,capsize=4,lw=1.8)
    a.text(-1.24,5,f'{data["score"]:.2f}',color=RED,va="center",fontweight="bold")
    for k in a.spines:
        b.spines[k].set_visible(False)
    b.set_xscale("log")
    b.set_xlim(1,500)
    b.set_xticks([1,2,5,10,20,50,100,200,500],["1","2","5","10","20","50","100","200","500"])
    b.set_ylim(0,1.025)
    b.set_xlabel("Number of independent new transits",labelpad=9)
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.tick_params(colors=INK,length=0,pad=5,which="both")
    b.grid(True,axis="y",lw=.8,color=SOFT)
    b.axhline(.8,ls=":",color=INK,lw=1.)
    m = np.geomspace(1,500,800)
    alpha = norm.ppf(data["size"])
    for label,row,color,style in cols:
        d = norm.ppf(row["one"] if "one" in row else row["power"])-alpha
        n = row["min_independent"] if "min_independent" in row else row["visits"]
        assert norm.cdf(d*np.sqrt(n-1)+alpha)<.8<=norm.cdf(d*np.sqrt(n)+alpha)
        b.plot(m,norm.cdf(d*np.sqrt(m)+alpha),style,color=color,lw=2.,label=label)
        b.plot(n,norm.cdf(d*np.sqrt(n)+alpha),"o",ms=5.,color=color)
    b.legend(loc="upper left",bbox_to_anchor=(-.08,-.23),ncol=2,frameon=False,fontsize=8.7)
    fig.text(.035,.915,"A test for a repeated line deficit needs fewer visits",fontsize=17,color=DARK,fontweight="bold")
    fig.text(.035,.855,"WASP-107 b     /     1% one-sided tests     /     Dots mark the first visit count reaching 80% power",color=INK)
    fig.text(.035,.116,"Green bars enclose predicted means for 28 planetary backgrounds,\nnine responses and varying stellar surfaces. The observed point\nshows one conservative standard deviation.",fontsize=9,color=INK,va="top",linespacing=1.4)
    fig.savefig(out.with_name("power.png"),dpi=155)
    out.write_text(json.dumps(dict(summary="Observed native score and power for repeatability, fixed low methane fits and uncertain backgrounds. Existing visit excluded from future counts.")))


if __name__=="__main__":
    run()
