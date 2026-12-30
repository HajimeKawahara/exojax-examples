"""Summarize the conditional test and the all-gas abundance posteriors."""
import csv
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from detail import Detail
from measure import BASE, CASES, GASES, R0, SCALE
from noise import segments
from run import WORK
from sensitivity import opened

INK = "#19354a"
PALETTE = ("#546379","#007e80","#bb5614")
LABELS = ("G395H", "G395H + SOSS", "G395H + SOSS + LRS")
TEX = (r"H$_2$O",r"CO$_2$","CO",r"CH$_4$",r"SO$_2$")
plt.rcParams.update({"font.size":10,"axes.labelcolor":INK,"axes.titlecolor":INK,
    "xtick.color":INK,"ytick.color":INK,"text.color":INK,"axes.edgecolor":"#bccad2",
    "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
    "figure.dpi":120,"savefig.dpi":180})


def read(path):
    with path.open() as stream:
        return {(r["gas"],r["case"]):r for r in csv.DictReader(stream)}


def save(fig,dest):
    for ext in (".png",".pdf"):
        fig.savefig(dest.with_suffix(ext),facecolor="white",bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


def changes(root,out):
    scores = read(root/"scores.csv")
    abundance = read(root/"abundance.csv")
    est = json.loads((root/"estimates.json").read_text())
    fig,(ax,bx) = plt.subplots(1,2,figsize=(12,6.4))
    fig.subplots_adjust(top=.78,bottom=.19,wspace=.15,left=.08,right=.97)
    fig.text(.04,.945,"WASP-39 b   /   What do individual G395H columns add?",weight="bold",size=16)
    for k,(label,color) in enumerate(zip(LABELS,PALETTE)):
        fig.text(.04+.19*k,.888,label,color=color,weight="bold",size=11)
    ax.set_title("Change in molecular support",loc="left",weight="bold",pad=12)
    bx.set_title("Abundance in the full model",loc="left",weight="bold",pad=12)
    for a in (ax,bx):
        a.set_ylim(4.52,-.52)
        for i in (0,2,4):
            a.axhspan(i-.5,i+.5,color="#f2f6f8",zorder=0)
        a.set_yticks(range(5),TEX)
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y",length=0,pad=7)
        a.grid(axis="x",color="#dce4e6",lw=.6,zorder=0)
    ax.axvline(0,color="#96a5b1",lw=1.3)
    ax.set_xlabel("ln K(native) − ln K(R = 300)")
    bx.set_xlim(-11.25,-.65)
    bx.set_xlabel("log₁₀ volume mixing ratio")
    for i,gas in enumerate(GASES[:5]):
        z = np.array(est["all"]["rep"])-est[gas]["rep"]
        step = z[:,3:]-z[:,:3]
        for j,(case,col) in enumerate(zip(CASES,PALETTE)):
            y = i+.265*(j-1)
            delta = float(scores[gas,case]["update"])
            ax.plot([0,delta],[y,y],lw=1.1,color=col,alpha=.55)
            ax.plot([min(step[:,j]),max(step[:,j])],[y,y],lw=3,color=col)
            ax.plot(delta,y,"o",color=col,ms=5)
            row = abundance[gas,case]
            for prefix,offset in (("B",-.047),("N",.047)):
                lo,mid,hi = (float(row[prefix+k]) for k in ("16","50","84"))
                yy = y+offset
                bx.plot([lo,hi],[yy,yy],color=col,lw=1.4)
                bx.plot(mid,yy,"o",color=col,mfc="white" if prefix=="B" else col,ms=4.6)
    handles = [Line2D([],[],marker="o",lw=0,color=INK,mfc=color,label=lab)
               for color,lab in (("white","R = 300"),(INK,"Native"))]
    bx.legend(handles=handles,ncol=2,loc="lower right",bbox_to_anchor=(1,1.01),
              frameon=False,borderaxespad=0,handletextpad=.2,columnspacing=1)
    fig.text(.04,.067,"Left   Heavy bars span the numerical repeats. Positive values favor the gas more at native sampling.",size=9)
    fig.text(.04,.03,"Right   Medians and central 68% intervals. All comparisons use the same G395H transit and fitted columns.",size=9)
    save(fig,out/"paired")


def prediction(root,t,lock,out):
    forecast = np.load(WORK/lock/"forecast.npz")
    power = read(WORK/lock/"power.csv")
    scores = read(root/"scores.csv")
    d = Detail(t)
    x = d(forecast["means"][0,1])
    z = d(t["yG"])
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11.4,5.55),gridspec_kw={"width_ratios":[1,1.13]})
    fig.subplots_adjust(top=.76,bottom=.265,wspace=.26,left=.09,right=.96)
    fig.text(.04,.935,"WASP-39 b   /   Predicting structure inside the bins",weight="bold",size=16)
    fig.text(.04,.873,"Conditional on the R = 300 G395H means and SOSS order 1  ·  3,328 columns in 178 bins",size=11)
    ax.set_title("Predicted and measured contrasts",loc="left",weight="bold",pad=11)
    for k,(label,col) in enumerate(zip(("NRS1","NRS2"),(PALETTE[1],PALETTE[2]))):
        indices = np.flatnonzero(t["det"]==k)
        groups = np.array_split(indices[np.argsort(x[indices])],10)
        xp = [x[g].mean() for g in groups]
        zp = [z[g].mean() for g in groups]
        se = [np.linalg.norm(d((np.isin(np.arange(len(x)),g)/len(g))*d.e)) for g in groups]
        ax.errorbar(xp,zp,yerr=se,fmt="o",ms=5,color=col,capsize=2,label=label,lw=1.2)
    lo,hi = ax.get_xlim()
    ax.plot([lo,hi],[lo,hi],color=INK,lw=1.3,ls="--",label="Agreement")
    ax.axhline(0,color="#96a5b1",lw=.8)
    ax.legend(frameon=False,loc="upper left",fontsize=8)
    ax.set_xlabel("Predicted mean (column error units)")
    ax.set_ylabel("Measured mean (column error units)")
    bx.set_title("Test of each gas-free prediction",loc="left",weight="bold",pad=11)
    bx.set_yticks(range(5),TEX)
    bx.set_ylim(4.5,-.55)
    bx.axvline(0,lw=1,color="#96a5b1")
    for i,gas in enumerate(GASES[:5]):
        z0 = float(scores[gas,"GS"]["z"])
        dist,cut = [float(power[gas,"GS"][k]) for k in ("mean_distance","critical")]
        bx.plot([0,dist],[i,i],lw=2,color="#a1c5c7")
        bx.plot([dist],[i],marker="o",mfc="white",mec=PALETTE[1],mew=1.5,ms=7,label="Expected" if i==0 else None)
        bx.plot([z0],[i],marker="o",color=INK,ms=5,label="Measured" if i==0 else None)
        bx.plot([cut],[i],marker="|",color=PALETTE[2],mew=2,ms=15,label="Threshold" if i==0 else None)
    bx.legend(frameon=False,ncol=3,loc="lower left",bbox_to_anchor=(-.015,-.37),fontsize=9,columnspacing=.8)
    bx.set_xlabel("Projection relative to omission (noise units)")
    fig.text(.04,.02,"Left   Groups follow the forecast. Bars use the within-bin noise covariance.     Right   Thresholds use the predictive mixture under omission.",size=8.6)
    save(fig,out/"prediction")


def spectrum(t,fit,out):
    with np.load(WORK/fit/"means.npz") as f:
        means = {b:f["GSM_N_"+b] for b in "SGM"}
    fig,axes = plt.subplots(2,3,figsize=(12,5.2),sharey="row",sharex="col",
                           gridspec_kw={"height_ratios":[2.45,1],"width_ratios":[2.1,2.5,1.5]})
    fig.subplots_adjust(left=.09,right=.97,top=.77,bottom=.2,hspace=.09,wspace=.09)
    fig.text(.04,.94,"WASP-39 b   /   One atmosphere across three instruments",weight="bold",size=16)
    fig.text(.04,.88,"Full model fitted to the individual G395H columns, SOSS order 1 and LRS. Each detector or instrument has its own offset.",size=10)
    for b,label,col,(ax,bx) in zip("SGM",("SOSS order 1","G395H at R = 300","LRS"),PALETTE,axes.T):
        w, mu = t["w"+b],means[b]
        group = segments(w,t["d"+b])
        if b=="G":
            w,mu = t["B"]@w,t["B"]@mu
            group = t["det"][Detail(t).start]
        key = "B" if b=="G" else b
        y,e = t["y"+key],t["e"+key]
        def depth(x):
            return x+BASE if b=="M" else 1.e6*(R0+x/SCALE)**2
        ax.set_title(label,loc="left",fontsize=11,weight="bold",color=col)
        ax.errorbar(w,depth(y),yerr=(depth(y+e)-depth(y-e))/2,fmt="o",ms=2.5,
                    color=col,alpha=.58,elinewidth=.7)
        for k in np.unique(group):
            ax.plot(w[group==k],depth(mu[group==k]),color=INK,lw=1.5)
        bx.axhspan(-1,1,color="#edf3f5")
        bx.axhline(0,color="#b4c3cd",lw=.9)
        bx.plot(w,(y-mu)/e,"o",ms=2.5,color=col,alpha=.75)
        bx.set_xlabel("Wavelength (µm)")
        bx.yaxis.grid(True,lw=.6,color="#dce4e6")
        for a in (ax,bx):
            a.margins(x=.04)
    axes[0,0].set_ylabel("Transit depth (ppm)")
    axes[1,0].set_ylabel("Residual / σ")
    fig.text(.04,.035,"Points show data with quoted 1σ errors. Lines show posterior means. Residuals use observed minus predicted values in the fitted coordinates.",size=9)
    save(fig,out/"spectrum")


if __name__ == "__main__":
    root,data = opened()
    out = Path(os.environ["W39_JOB"])
    changes(root,out)
    prediction(root,data,sys.argv[1],out)
    spectrum(data,sys.argv[2],out)
