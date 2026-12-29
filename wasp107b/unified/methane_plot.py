"""How the same 3,007 columns can nearly cancel their own methane preference."""
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

U = Path("work/unified")
DARK,INK,TEAL,RED = "#142e3f","#546575","#087975","#c4502c"


def read(j,k):
    return json.loads((U/j/(k+".json")).read_text())


def rows():
    patterns = {}
    for job in ("uLinePoints","uGradLines","uLowMixLines"):
        data = read(job,"tests")
        assert data["names"][3]=="CH4"
        patterns.update(data["tests"])
    q = read("uMatchMix","partition")
    for i,name in enumerate(q["names"]):
        src,tag = name.split("/")
        scores = read(src,"scores")
        k = min((k for k in scores if k.rsplit("_",1)[0]==tag),key=lambda k:scores[k]["cost"])
        row = scores[k]
        p = row["p"]
        fit = patterns[src+"/"+k]
        b,x = [q[key]["q"][i] for key in ("means","extra")]
        all_q = np.r_[row["cost"],b,x,row["cost"]-b-x,row["chi"]["F322W2"]]
        if i==0:
            assert tag.endswith("fulloff")
            zero = all_q
        label = tag.split("-full")[1]
        press = int(label.split("-")[-1]) if "-step-" in label else 0
        yield [src+"/"+k,0. if p[6]<-20 else 10.**(p[6]+6),press,p[1],*(all_q-zero),
               fit["z"][3],fit["joint"],fit["maximum"]]


def plot(r,out):
    # Values in the plot are changes from the same omission fit.
    choose = [0,1,2,3,4,5,6,7,8,11,14]
    labels = []
    for i in choose:
        _,gas,pressure = r[i][:3]
        labels.append(("Omitted" if not gas else f"{gas:.2f}")+
                      (f"  /  {pressure} µbar" if pressure else ""))
    a = np.array([r[i][4:] for i in choose])
    y = -np.arange(len(a),dtype=float)
    y[-2:] -= .65
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":DARK,"font.size":10})
    fig,axes = plt.subplots(1,2,figsize=(12.5,6.9),gridspec_kw={"width_ratios":[1.56,1.]})
    fig.subplots_adjust(left=.151,right=.962,top=.756,bottom=.177,wspace=.16)
    text = lambda x,y,t,s=10,c=INK,w="normal":fig.text(x,y,t,fontsize=s,color=c,fontweight=w)
    text(.042,.928,"WASP-107 b   /   The spectrum within the bins tests methane",17,DARK,"bold")
    text(.042,.882,"Mix   ·   Each point uses a planet fitted to all five visits. The two colored bars partition the same 3,007 G395H columns.",10)
    text(.042,.790,"CH₄ (ppm)",11,DARK,"bold")
    text(.162,.804,"Change in residual cost from omission",12,DARK,"bold")
    text(.162,.764,"■   528 means",10,TEAL)
    text(.292,.764,"■   Additional detail",10,RED)
    text(.467,.764,"◆   All data",10,DARK)
    text(.667,.804,"Methane line residual",12,DARK,"bold")
    text(.667,.764,"Negative values indicate weaker structure",10)
    for ax in axes:
        ax.set_ylim(y[-1]-.6,.55)
        ax.set_yticks(y)
        ax.tick_params(length=0,colors=INK,pad=7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.axhspan(y[9]-.5,y[8]-.5,color="#eff4f5",zorder=-2)
        ax.axhspan(y[-1]-.5,y[9]-.5,color="#eff4f5",zorder=-2)
        ax.grid(axis="x",color="#d3dfe4",lw=.65)
    l,g = axes
    l.set_yticklabels(labels,color=DARK)
    l.axvline(0,color=INK,lw=.8)
    l.barh(y,a[:,1],height=.49,color=TEAL)
    l.barh(y,a[:,2],height=.49,color=RED)
    l.plot(a[:,0],y,"D",ms=6,color=DARK,mec="white",mew=.85)
    l.set_xlim(-9,9)
    l.set_xticks([-8,-6,-4,-2,0,2,4,6,8])
    l.set_xlabel("ΔQ     ·     Lower is better",color=INK,labelpad=8)
    g.set_yticklabels([])
    g.axvspan(-4.,-2.777,color="#f3d7cc",alpha=.53,lw=0)
    g.axvline(-2.777,color=RED,lw=1.,ls="--")
    g.scatter(a[:,5],y,c=np.where(a[:,5]<-2.777,RED,TEAL),s=43,zorder=2)
    for z,at in zip(a[:,5],y):
        left = -3.16<z<-2.777
        g.text(z+(-.06 if left else .066),at,f"{z:.2f}",color=DARK,
               ha="right" if left else "left",va="center",fontsize=9.5)
    g.set_xlim(-3.94,-1.65)
    g.set_xticks([-3.8,-3.4,-3.,-2.6,-2.2,-1.8])
    g.set_xlabel("Residual in noise units",color=INK,labelpad=8)
    text(.042,.060,"Last two rows use a deep abundance and 100-fold depletion above 30 µbar. Diamonds include other visits, 13 extra columns and the two scale constraints.",9)
    text(.042,.027,"The line test uses only extra detail. Red shading starts at the negative 5% cutoff for the largest absolute residual across eleven patterns at a fixed spectrum.",9)
    fig.savefig(out.with_name("methane.png"),dpi=174,facecolor="white")


def run():
    out = Path(os.environ["MCEG_RESULT"])
    r = list(rows())
    assert len(r)==16 and r[7][1]<r[8][1] and r[11][2]==r[14][2]==30
    with out.with_name("methane.csv").open("w") as f:
        c = csv.writer(f)
        c.writerow("fit,deep_ppm,step_microbar,K,dQ,dQ_means,dQ_detail,dQ_rest,dQ_F322W2,z_CH4,p_joint,p_peak".split(","))
        c.writerows(r)
    plot(r,out)
    out.write_text(json.dumps(dict(summary="Components of the total methane cost evaluated at the respective joint fits. All G395H means are overlap weighted.")))


if __name__=="__main__":
    run()
