"""Compare four abundances on matched data and in the published retrievals."""
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sampling_plot import BLUE, DARK, INK, RED, SOFT, read
from sing import ERROR, PUBLISHED


def intervals():
    a,b = [read(job,"odds") for job in ("uOddsEF","uOddsFG")]
    assert a["groups"][0]==["uGasERef","uGasFRef"] and b["groups"][0]==["uGasFRef","uGasGRef"]
    assert a["runs"]["B"]["integrals"]["gas"]==b["runs"]["A"]["integrals"]["gas"]
    runs = [x["runs"][i]["integrals"]["gas"]["base"] for x,i in ((a,"A"),(a,"B"),(b,"B"))]
    views = ["Edge-means","Edge-native","Edge-sing"]
    assert a["labels"]==b["labels"]
    for view in views:
        i = a["labels"].index(view)
        for name,r in zip("EFG",runs):
            assert r["ess"][i]>=100 and r["peak"][i]<.1
            ref = read("uGas"+name+"Ref","reference")
            assert ref["labels"][i]==view and ref["error"][i]<.1
            for gas in ("H2O","CO2","CO","CH4"):
                yield view,name,gas,*r["quantile"][gas][i]
    for key in ("ATMO","NEMESIS"):
        lo,hi = ERROR[key]
        for j,gas in enumerate(("H2O","CO2","CO","CH4")):
            x = PUBLISHED[key][1+j]
            yield key,"published",gas,x-lo[j],x,x+hi[j]


def plot(rows,dest):
    fig,axes = plt.subplots(1,4,figsize=(13,6.3))
    fig.subplots_adjust(left=.19,right=.98,top=.745,bottom=.207,wspace=.16)
    def note(x,y,t,n=10,color=INK,bold=False):
        fig.text(x,y,t,color=color,fontsize=n,weight="bold" if bold else "normal")
    note(.04,.923,"WASP-107 b   /   Which abundances move with sampling?",18,DARK,True)
    note(.04,.867,"The first three rows use five transits with Edge errors.  Only G395H changes.  Horizontal scales differ by gas.",11)
    labels = ["528 means","3,007 columns","576 Sing points","ATMO","NEMESIS"]
    colors = ["#3c6595",BLUE,RED,INK,INK]
    bounds = [(-3.1,-1.25),(-4.6,-2.),(-5.,-1.55),(-11.,-5.)]
    ticks = [[-3,-2.5,-2,-1.5],[-4.5,-3.5,-2.5],[-5,-4,-3,-2],[-11,-9,-7,-5]]
    for i,(gas,title,ax) in enumerate(zip(("H2O","CO2","CO","CH4"),("H₂O","CO₂","CO","CH₄"),axes)):
        ax.spines[:].set_visible(False)
        ax.set_title(title,weight="bold",color=DARK,fontsize=14,pad=9)
        ax.set(xlim=bounds[i],xticks=ticks[i],yticks=range(4,-1,-1),ylim=(-.43,4.55))
        ax.set_yticklabels(labels if i==0 else [""]*5)
        ax.tick_params(length=0,pad=6,colors=INK,labelsize=10.5)
        ax.grid(axis="x",lw=.8,color=SOFT)
        ax.axhspan(-.43,1.45,color="#f4f7f9",zorder=-1)
        for line,c in zip(ax.get_yticklabels(),colors):
            line.set_color(c)
            line.set_fontweight("bold")
        for j,(_,_,_,lo,med,hi) in enumerate(r for r in rows if r[2]==gas):
            assert bounds[i][0]<lo<=med<=hi<bounds[i][1]
            pos = j//3 if j<9 else j-6
            y = 4-pos+(.19*(1-j%3) if j<9 else 0.)
            ax.plot([lo,hi],[y,y],lw=1.65,color=colors[pos],solid_capstyle="round")
            ax.plot(med,y,"o" if j<9 else "D",ms=6,color=colors[pos],mec="white",mew=.6)
    note(.19,.107,"log₁₀ mole fraction     /     Circles and bars give medians and 16th–84th percentiles in runs E, F and G from top to bottom.")
    note(.19,.052,"Diamonds show the estimates and 1σ errors in Sing et al. (2024), Extended Data Table 2.  Their models use different assumptions.")
    fig.savefig(dest,dpi=158)
    plt.close(fig)


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    rows = list(intervals())
    assert len(rows)==44
    with out.with_name("abundances.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["case","run","gas","lower_log10","central_log10","upper_log10"])
        w.writerows(rows)
    plot(rows,out.with_name("abundances.png"))
    out.write_text(json.dumps(dict(summary="Edge posterior intervals in three runs and the published Sing et al. retrievals. Numerical sensitivity is largest for Sing's 576 data.")))
