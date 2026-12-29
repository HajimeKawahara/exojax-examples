"""Show how much signal and discrimination survive averaging G395H."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sampling_plot import BLUE, DARK, INK, RED, SOFT, U, read


def run():
    out = Path(os.environ["MCEG_RESULT"])
    target = {s:read("uChord"+s,"plans") for s in ("Top","Bottom")}
    largest = max(v[k]["union"]["worst"]["n"] for v in target.values() for k in ("native","means"))
    step = int(np.ceil(largest/60))*10
    terms = read("uCOHighCheck","checks")["pairs"]
    start = "noiseThree-full"
    end = "ppb30_510"
    f = np.load(U/"uCOHigh/forecasts.npz")
    train = np.load("work/split/train.npz")
    w,x,b = (train[k] for k in ("wave","bwave","b"))
    labels = ["More CO at low pressure","More CO at high pressure"]
    fig = plt.figure(figsize=(12.7,6.65))
    title = lambda x,y,t,s=10,c=INK: fig.text(x,y,t,va="top",fontsize=s,
                                          color=c,weight="bold" if s>=12 else "normal")
    title(.045,.958,"CO at different pressures changes the fine structure",18,DARK)
    title(.045,.889,"WASP-107 b     /     Two alternative profiles with a transition at 30 µbar     /     Each compared to uniform CO",11)
    title(.045,.808,"A   ·   Change in the predicted spectrum at 510 K",12,DARK)
    title(.641,.808,"B   ·   Independent G395H transits",12,DARK)
    ax = fig.add_axes([.66,.28,.285,.423])
    ax.spines[:].set_visible(False)
    ax.set(xticks=np.arange(0,largest*1.08,step),yticks=[],xlim=(0,largest*1.18),ylim=(-.48,1.75))
    ax.tick_params(length=0,labelcolor=INK)
    ax.grid(True,axis="x",color=SOFT)
    ax.set_axisbelow(True)
    ax.set_xlabel("Visits for 81% power at 1% size",color=INK,labelpad=8)
    for i,(side,tag) in enumerate(zip(("Top","Bottom"),("upper","deep"))):
        name = start+"CO-"+tag+"-4-30@"+end
        id0,id1 = "uCOAnchor/"+start+end,"uCOAnchor/"+name
        p = terms[id0+" "+id1]["tests"]
        d,s,t = [p[k]["distance"] for k in ("columns","detail","bin_only")]
        np.testing.assert_allclose(d*d,s*s+t*t,atol=1.e-7)
        title(.088,.734-i*.305,labels[i],10,DARK)
        title(.323,.734-i*.305,f"{s*s/d**2:.1%} of squared distance in the detail",10,BLUE)
        axis = fig.add_axes([.088,.520-i*.305,.487,.157])
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0,labelcolor=INK)
        delta = (f[id1]-f[id0])[:len(w)]
        axis.axhline(0.,color=INK,lw=.7)
        axis.plot(w,delta,color=BLUE,lw=1.,label="Native prediction")
        axis.plot(x,b@delta,"o-",color=RED,ms=3.,lw=1.45,label="Mean in each bin")
        axis.set(xlim=(4.52,4.82),ylim=(-80,80),yticks=[-60,0,60],
                 xticks=np.arange(4.52,4.83,.05))
        axis.set_ylabel("Δ depth (ppm)",color=INK,labelpad=6)
        if i:
            axis.set_xlabel("Wavelength (µm)",color=INK,labelpad=6)
        else:
            axis.set_xticklabels([])
        ax.text(0,1.42-i,labels[i],weight="bold",color=DARK,fontsize=10)
        for k,c,dy in (("native",BLUE,.12),("means",RED,-.13)):
            n = target[side][k]["union"]["worst"]["n"]
            ax.barh(1-i+dy,n,height=.20,color=c)
            ax.text(n+.025*largest,1-i+dy,str(n),va="center",color=c,weight="bold")
    title(.088,.090,"●   3,007 columns",10,BLUE)
    title(.231,.090,"●   528 means",10,RED)
    title(.088,.05,"Fractions use the full matched G395H range. The curves show a subset.",9)
    title(.66,.108,"One linear contrast per test covers three",9)
    title(.66,.078,"temperatures, nine instrument responses and",9)
    title(.66,.048,"three treatments of stellar heterogeneity.",9)
    fig.savefig(out.with_name("co.png"),dpi=155)
    out.write_text(json.dumps(dict(summary="Fitted changes in CO spectra. The full-band fractions use fixed predictions. Repeat counts include the uncertainty in the stellar and instrumental response.")))


if __name__=="__main__":
    run()
