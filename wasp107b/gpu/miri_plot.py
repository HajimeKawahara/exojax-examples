"""Show the frozen MIRI forecasts, statistic and one-visit sensitivity checks."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from forecast import ROOT,read
from miri import spectra
from spectrum_plot import style,BLUE,RED,GREEN,GRAY,INK
from transport import continuum,remove
from visits import rebin


def run():
    style()
    out = Path(os.environ["MCEG_RESULT"])
    data = json.loads((ROOT/"miriCheck/check.json").read_text())
    score = json.loads((ROOT/"visitArchive/scores.json").read_text())["MIRI"]["primary"]
    limit = score["limit"][0]*score["ppm_factor"][0]
    h = read("reportedAxes/weights.npz")["MIRI_weights"]
    source = read("regMIRI/predictions.npz")
    label,edges,y,s = next(spectra())
    w = edges.mean(0)
    x = continuum(w,2)/s[:,None]
    f = dict(zip(source["names"],rebin(source,edges).transpose(1,0,2)))
    fig = plt.figure(figsize=(12.4,6.1),layout="constrained")
    grid = fig.add_gridspec(2,2,height_ratios=[2.6,1.],width_ratios=[1.36,1])
    top = fig.add_subplot(grid[0,0])
    bot = fig.add_subplot(grid[1,0],sharex=top)
    side = fig.add_subplot(grid[:,1])
    fig.suptitle("The 7.4 µm sulfur band is shallower than predicted",fontsize=16,
                 fontweight="bold",ha="left",x=.056)
    top.errorbar(w,y,yerr=s,fmt="o",ms=4,color=INK,lw=1.1,zorder=4,label="Welbanks et al.")
    models = [("full_sulfurMeans","Coupled, bins",RED),("uniform","Free, bins",BLUE),
              ("full_uniform","Free, native",GREEN),("Fig2_ATMO","Sing ATMO values",GRAY)]
    for k,name,c in models:
        v = f[k][:,0]
        line = y-remove(x,(y-v)/s)*s
        top.plot(w,line,color=c,lw=1.85,label=name)
        np.testing.assert_allclose(h@v,h@line,atol=1.e-7)
    top.set(title="One MIRI transit   /   continuum adjusted for display",ylabel="Transit depth (ppm)",
            ylim=(19820,22220))
    top.legend(ncols=2,loc="upper left",columnspacing=1.1)
    top.tick_params(labelbottom=False)
    bot.bar(w,h,.132,color=np.where(h<0,RED,BLUE))
    bot.axhline(0.,lw=.6,color=INK)
    bot.set(xlabel="Wavelength (µm)",ylabel="Signed weight",xlim=(5.48,8.98),ylim=(-.26,.26))
    for ax in (top,bot):
        ax.axvspan(7.1,7.8,color="#F4EAE5",alpha=.65,zorder=-1)
    labels = []
    side.grid(False)
    side.grid(axis="x")
    for i,(k,name,c) in enumerate(models):
        v = h@f[k]
        labels.append(name)
        side.plot([min(v),max(v)],[i,i],color=c,lw=6,solid_capstyle="round")
        side.plot(v[0],i,"o",color=c,ms=9,mec="white")
        side.text(v[0]+28,i,f"{v[0]:.0f}",va="center",color=c,fontsize=9)
    side.axhline(3.5,color="#CDD6DE",lw=1.1)
    side.axvline(limit,c=RED,lw=1.35,ls="--")
    side.text(limit+18,-.85,f"Reject above {limit:.0f}",color=RED,fontsize=10,ha="left")
    for i,(lab,d) in enumerate(data.items(),len(labels)):
        labels.append({"Welbanks":"Welbanks et al.","Eureka":"Dyrek, Eureka!"}.get(lab,"Dyrek, "+lab))
        u = d["baseline"]
        c = INK if i==4 else GRAY
        side.errorbar(u["contrast"],i,xerr=u["correlated"]["sd"],fmt="o",ms=6,c=c,capsize=3)
        side.text(u["contrast"]+78,i,f'{u["contrast"]:.0f}',va="center",color=c,fontsize=9)
    side.set(yticks=range(len(labels)),yticklabels=labels,ylim=(7.65,-1.2),xlim=(-972,-85),
             xlabel="Signed contrast (ppm)",title="Forecasts and four reductions of one transit")
    side.tick_params(axis="y",length=0)
    fig.savefig(out.with_name("miri.png"))
    out.write_text(json.dumps(dict(summary="MIRI forecast and one-transit robustness. Points in the lower group share data. Bars show the correlated-law standard error.",
         metrics=dict(threshold=dict(value=limit,unit="ppm")))))


if __name__=="__main__":
    run()
