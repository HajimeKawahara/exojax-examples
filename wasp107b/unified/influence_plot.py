"""Report the G395H prediction changes for every fitted deletion."""
import csv
import json
import os
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from sampling_plot import DARK, INK, BLUE, RED, SOFT, U, read


def difference(d,prefix):
    i,j = [d["names"].index(prefix+"means"+t+"_510") for t in ("base","CS2-deep-4-300")]
    region = d["windows"]["4.52-4.82"]
    return np.array([v[j]-v[i] for v in (d["extra"],region["first"]["q"],region["last"]["q"])])


def run():
    out = Path(os.environ["MCEG_RESULT"])
    with (U/"uShortAtlas/channels.csv").open() as f:
        obs = list(csv.DictReader(f))
    w = {k:np.array([float(r["micron"]) for r in obs if r["instrument"]==k])
         for k in ("F444W","MIRI")}
    d = read("uCSPositionsCost","windows")
    old = read("uCSWindows","windows")
    full = difference(old,"uCSSampling/noiseThree-")
    rows = []
    for name in d["names"]:
        if not name.endswith("base_510"):
            continue
        prefix = name.removesuffix("meansbase_510")
        k,start,width = re.search(r"-(F444W|MIRI)x(\d+)x(\d+)-$",prefix).groups()
        i,n = int(start),int(width)
        vals = difference(d,prefix)
        if (n==3 and i in (9,10)) or (n==20 and i in (42,44)):
            peak = "peak" if i in (10,44) else ""
            ref = difference(old,"uCSInfluence/noiseThree-"+peak+k+"-")
            np.testing.assert_allclose(vals,ref,atol=.01,rtol=0.)
        rows.append((k,n,i,w[k][i],w[k][i+n-1],*vals))
    rows.sort()
    assert len(rows)==172 and len(d["names"])==344
    with out.with_name("deletions.csv").open("w") as f:
        doc = csv.writer(f)
        doc.writerow(["visit","count","index","blue_um","red_um","detail_dQ","CO_first_dQ","CO_last_dQ"])
        doc.writerows(rows)

    fig,ax = plt.subplots(1,2,figsize=(12,5.7),sharey=True,gridspec_kw={"width_ratios":[1.6,1]})
    fig.subplots_adjust(left=.075,right=.98,bottom=.255,top=.727,wspace=.09)
    for panel,k in zip(ax,("MIRI","F444W")):
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0,pad=6,colors=INK)
        panel.grid(True,axis="y",color=SOFT,lw=.8)
        panel.set_axisbelow(True)
        panel.axhline(0,color=DARK,lw=1)
        panel.axhline(full[0],color=INK,ls="--",lw=1)
        if k=="MIRI":
            panel.axvspan(6.49,6.79,color="#f8e9d8",zorder=-2,lw=0)
        for n in ((1,3) if k=="MIRI" else (20,)):
            a = np.array([r[2:] for r in rows if r[1]==n])
            np.testing.assert_array_equal(a[:,0],np.arange(len(w[k])-n+1))
            x = a[:,1:3].mean(1)
            color = INK if n==1 else BLUE
            panel.plot(x,a[:,3],color=color,lw=1.6,marker="o" if n==1 else "s",ms=3,
                       label=f"{n} channel"+("s" if n>1 else ""))
            close = a[:,3]>.01
            panel.scatter(x[close],a[close,3],color=RED,s=30,ec="white",lw=.6,zorder=4)
            print(k,n,"reversals",a[close,0],"range",a[:,3].min(),a[:,3].max(),flush=True)
        panel.legend(frameon=False,loc="lower left",bbox_to_anchor=(.29 if k=="MIRI" else .51,1.009),
                     ncol=2,fontsize=9,handlelength=1.9,borderaxespad=0.)
        panel.set_title("A   ·   MIRI" if k=="MIRI" else "B   ·   F444W",loc="left",
                        fontsize=12,color=DARK,fontweight="bold",pad=8)
        panel.set_xlabel("Center of omitted block (µm)",labelpad=8,color=INK)
        panel.margins(x=.03,y=.1)
    ax[0].set_ylabel("ΔQ on G395H detail",color=INK,labelpad=7)
    fig.text(.035,.907,"Which other wavelengths change the prediction of G395H lines?",
             color=DARK,fontsize=16,fontweight="bold")
    fig.text(.035,.836,"ΔQ compares declining with uniform CS₂. Negative values favor the decline. Red marks a reversal above +0.01.",color=INK)
    fig.text(.035,.075,f"Fit the 528 means and the other visits at 510 K, then predict the 2,479 remaining contrasts. Dashed line with all external rows (ΔQ = {full[0]:.2f}).\n"
             "Shading marks the shared MIRI channels at 6.567 and 6.717 µm. Adjacent deletions overlap. All visits were used previously.",
             va="center",fontsize=9.5,color=INK)
    fig.savefig(out.with_name("influence.png"),dpi=155)
    out.write_text(json.dumps(dict(summary="G395H conditional prediction costs across 172 overlapping deletions in two other transits. Descriptive comparison on spent data.")))


if __name__=="__main__":
    run()
