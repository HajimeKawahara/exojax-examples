"""Separate temperature profiles for the means and additional coordinates."""
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from forecast import ROOT,read
from increment import decomposition
from observations import Observation,inputs,matched,means,total
from spectrum_plot import style,BLUE,RED,GREEN,INK


def partition(out,cases):
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    f = read("thermometry/fits.npz")
    states = {k[6:-2]:z for k,z in f.items() if k.startswith("means_") and k.endswith("_y")}
    keys = [k for k in states if k not in ("slope","free")]
    scores = {}
    for cut in (0.,.99):
        bins,cols = matched(g,cut)
        for law in ("correlated","broad","formal","ld","base"):
            c = total(g,law)
            raw = Observation(y,c,g["wave"],mask=cols)
            test = decomposition(raw,means(g,c,bins),states,[(k,"free") for k in keys])
            scores[("strict_" if cut else "")+law] = test["contrasts"]
    rows = []
    for k in keys:
        def gain(tag):
            return .5*(cases[tag]["free"]["cost"]-cases[tag][k]["cost"])
        change = {law:v[k+"-free"]["additional"]["gain"] for law,v in scores.items()}
        rows.append(dict(profile=k,means=gain("means"),columns=gain("columns"),
                         refit=gain("columns")-gain("means")-change["correlated"],**change))
    with out.with_name("temperature.csv").open("w") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    style()
    out = Path(os.environ["MCEG_RESULT"])
    cases = json.loads((ROOT/"thermometry/profile.json").read_text())
    cases["added"] = json.loads((ROOT/"thermalRetry/profile.json").read_text())
    partition(out,cases)
    fig,axes = plt.subplots(1,2,figsize=(10.,4.4),layout="constrained")
    metrics = {}
    for k,color,text,mark in [("means",BLUE,"528 means","o"),("columns",GREEN,"3,007 columns","s"),
                             ("added",RED,"2,479 extra coordinates","^")]:
        rows = cases[k]
        best = rows["free"]
        for ax,tag,par,xmax in zip(axes,["line","structure"],["lines","structure"],[805,1008]):
            data = sorted((int(l.removeprefix(tag)),v["cost"]-best["cost"]) for l,v in rows.items()
                          if l.startswith(tag) and l.removeprefix(tag).isdigit())
            t,q = np.array(data).T
            assert q.min()>-.05 and best["status"]>0
            ax.plot(t,q,marker=mark,markersize=4,linewidth=1.45,color=color,label=text)
            ax.scatter([best[par]],[0.],s=62,marker=mark,color=color,ec="white",lw=.65,zorder=4)
            ax.set(xlabel="Temperature (K)",xlim=(300,xmax),ylim=(-.36,12.),yticks=np.arange(0,13,2))
            metrics[k+"_"+tag] = dict(value=best[par],unit="K")
    axes[0].set_ylabel("Profile deviance above minimum")
    axes[0].set_title("Molecular line strengths and widths",fontsize=11)
    axes[1].set_title("Scale height and continuum",fontsize=11)
    axes[1].legend(loc="upper right")
    fig.suptitle("WASP-107 b    /    Temperatures varied independently",fontsize=14,weight="bold",color=INK)
    fig.savefig(out.with_name("thermal.png"))
    out.write_text(json.dumps(dict(summary="Diagnostic profiles relative to each free minimum. No confidence levels assigned.",metrics=metrics)))


if __name__=="__main__":
    run()
