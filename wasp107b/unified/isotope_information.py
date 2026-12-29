"""Distinguish a measured fit cost from power for two specified planets."""
import csv
import json
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from pairs import power, required, SIZE
from sampling_plot import U, read, setup, BLUE, DARK, RED, INK, SOFT


def contrasts(src):
    for name in ("agreement.csv","windows.json"):
        assert (U/src/name).read_bytes()==(U/"uIsotopeWindows"/name).read_bytes()
    out = []
    cache = {}
    with (U/src/"agreement.csv").open() as f:
        for r in csv.DictReader(f):
            if r["window"]!="4.87-4.95" or r["order"]!="first":
                continue
            costs = []
            for label in r["models"].split(","):
                job,k = label.split("/")
                if job not in cache:
                    cache[job] = read(job,"scores")
                costs.append(cache[job][k]["cost"])
            a,b = float(r["means"]),float(r["detail"])
            data = dict(view=r["view"],change=r["change"],delta_Q=costs[1]-costs[0],
                        fraction_in_detail=b/(a+b),fraction_in_window=r["fraction"])
            for mode,x in zip(("means","columns"),(a,a+b)):
                n = int(np.ceil(required(SIZE)**2/x))
                assert power(np.sqrt((n-1)*x))<.8<=power(np.sqrt(n*x))
                data[mode+"_power"] = power(np.sqrt(x))
                data[mode+"_visits"] = n
            out.append(data)
    assert len(out)==31
    return out


def figure(rows,path):
    tags = "both@0 both@0.5 both@2 both@4 both@16 CO@0 CO@4 CO@16 CO2@16".split()
    y = np.arange(len(tags))[::-1]
    labels = [k.replace("both","Both").replace("@"," × ").replace("CO2","CO₂") for k in tags]
    def series(key,view="noiseMix-means"):
        items = {r["change"]:r[key] for r in rows if r["view"]==view}
        return np.array([items[t] for t in tags])
    fig = plt.figure(figsize=(12.5,6.55))
    def title(x,h,s,n=10,c=INK):
        fig.text(x,h,s,color=c,fontsize=n,va="top",weight="bold" if n>11 else "normal")
    title(.04,.96,"The extra G395H detail is sensitive to ¹³CO",18,DARK)
    title(.04,.89,"WASP-107 b     /     Carbon isotope ratio relative to the reference in CO, CO₂ or both gases",11)
    title(.04,.80,"A   ·   Cost of changing ¹³C / ¹²C",13,DARK)
    title(.575,.80,"B   ·   Power for a new G395H transit",13,DARK)
    a,b = [fig.add_axes([x,.21,w,.472]) for x,w in ((.13,.366),(.59,.36))]
    for ax in (a,b):
        setup(ax,len(tags))
        ax.axhspan(.5,1.5,color="#fdf0e6",zorder=0)
        for j in [3.5,.5]:
            ax.axhline(j,color=SOFT,lw=1.)
    a.axvline(0,color=INK,lw=.9)
    for i,(key,name,c,marker) in enumerate([("","Columns",BLUE,"o"),("-means","Means",RED,"s"),("-sing","Sing et al.",INK,"^")]):
        a.plot(series("delta_Q","noiseMix"+key),y+.23*(1-i),marker,color=c,ms=6,label=name)
    a.set(yticks=y,yticklabels=labels,xticks=np.arange(-5,31,5),xlim=(-7,31))
    a.set_xlabel("Change in fitted Q relative to reference",color=INK,labelpad=9)
    p,q = series("means_power"),series("columns_power")
    b.hlines(y,p,q,color="#adc3c7",lw=2.5)
    b.plot(q,y,"o",ms=7,color=BLUE,label="3,007 columns")
    b.plot(p,y,"s",ms=5.5,color=RED,label="528 means")
    b.set(yticks=[],xticks=np.arange(0,1.01,.2),xlim=(-.025,1.025))
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.set_xlabel("Probability of distinguishing two fixed spectra at 1% size",color=INK,labelpad=9)
    for ax in [a,b]:
        ax.legend(loc="lower left",bbox_to_anchor=(-.03,1.),frameon=False,
                  ncol=3,handletextpad=.12,columnspacing=1.6,labelcolor=DARK)
    title(.04,.071,"A uses each G395H selection with four other visits. B takes both spectra from fits to the means and the other visits.")
    title(.04,.039,"The highlighted change affects CO alone. It would require different isotope ratios in CO and CO₂.")
    fig.savefig(path,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    values = contrasts(sys.argv[1])
    with out.with_name("information.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)
    figure(values,out.with_name("isotopes.png"))
    out.write_text(json.dumps(dict(summary="Scores from different selections and a separate fixed-pair illustration on the same support. The two split checks agree byte for byte.")))
