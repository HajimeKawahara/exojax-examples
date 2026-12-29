"""Plot the 26 channels removed together in the sulfur edge check."""
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np

from sampling_plot import read, DARK, INK, BLUE, RED, SOFT


def run():
    out = Path(os.environ["MCEG_RESULT"])
    rows = []
    plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","axes.labelcolor":INK})
    fig,axes = plt.subplots(1,2,figsize=(12,5.6),gridspec_kw={"width_ratios":[1.55,1.]})
    fig.subplots_adjust(left=.088,right=.975,bottom=.244,top=.734,wspace=.205)
    runs = {k:read("uBandEdges"+k,"edges") for k in ("CS","Omit")}
    for ax,k in zip(axes,("F444W","MIRI")):
        ax.spines[:].set_visible(False)
        ax.grid(True,axis="y",lw=.8,color=SOFT)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6,colors=INK)
        ax.set_xlabel("Wavelength (µm)",labelpad=8)
        camera = k=="F444W"
        if camera:
            ax.set_ylabel("Transit depth (ppm)",labelpad=7)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_title("A   ·   NIRCam F444W" if camera else "B   ·   MIRI LRS",loc="left",
                     pad=12,fontsize=12,color=DARK,fontweight="bold")
        for tag,color,label in [("CS",BLUE,"With CS₂"),("Omit",RED,"Without CS₂")]:
            forecasts = []
            for src,a in runs[tag].items():
                for law in ("Three","MIRIHalf"):
                    r = a[law+"/"+k]
                    assert r["training"]
                    w = np.array(r["wave"])
                    n = len(w)
                    assert n==(22 if camera else 4)
                    y,e,s = [np.array(r[f])[:n] for f in ("data","error","sd")]
                    for x,d,h,t in zip(w,y,e,s):
                        rows.append([k,law,tag,src,x,d,d-h,t])
                    if law=="Three":
                        forecasts.append([y-e,s])
            assert len(forecasts)==2
            pred,sd = np.mean(forecasts,axis=0)
            delta = np.abs(np.diff(forecasts,axis=0))
            print(k,tag,delta[0,0].max(),delta[0,1].max(),flush=True)
            ax.fill_between(w,pred-sd,pred+sd,color=color,alpha=.14,lw=0.)
            ax.plot(w,pred,color=color,ls="-" if tag=="CS" else "--",lw=2.1,
                    marker="." if not camera else None,label=label)
        ax.scatter(w,y,s=24 if camera else 44,fc=DARK,ec="white",lw=.65,zorder=6,
                   label="Measured depth")
        if camera:
            ax.set_xticks(np.arange(4.55,4.86,.05))
        else:
            ax.set_xticks(w,[f"{x:.3f}" for x in w])
        pos = 2 if camera else 1
        for j in (pos,n-pos):
            ax.axvline(w[j-1:j+1].mean(),ls=":",color=INK,lw=.8)
        ax.margins(x=.06,y=.10)
    fig.text(.04,.91,"One atmosphere predicts two bands left out together",color=DARK,
             fontsize=17,fontweight="bold")
    fig.text(.04,.845,"WASP-107 b     /     0.03 ppm methane     /     Three covariance model     /     All G395H columns retained",color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.974,.949),
               frameon=False,fontsize=9,ncol=1)
    fig.text(.04,.082,"Shading shows one predictive standard deviation, including noise. Dotted lines separate the rows shared by both windows\nfrom the blue and red edges. The positions were selected on these measurements.",color=INK,fontsize=9.5,va="center")
    fig.savefig(out.with_name("edges.png"),dpi=155)
    with out.with_name("channels.csv").open("w") as f:
        doc = csv.writer(f)
        doc.writerow(["instrument","law","CS2_model","run","micron","observed_ppm","forecast_ppm","predictive_sd_ppm"])
        doc.writerows(rows)
    out.write_text(json.dumps(dict(summary="Conditional channel predictions from two runs per model. No adjustment for choosing these locations.")))


if __name__=="__main__":
    run()
