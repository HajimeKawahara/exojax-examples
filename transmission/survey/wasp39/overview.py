"""Plot the coverage comparison using only the recorded aggregate tables."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from check_results import indexed, rows


def plot(out):
    ref = indexed("scores") | indexed("verification")
    abund = indexed("followupAbundance")
    fine = {(r["gas"],r["case"]):float(r["update"]) for r in rows("temperature")
            if r["step_K"]=="18.75" and r["stable"]=="True"}
    for r in rows("grids"):
        if r["grid"]=="temperature_18.75K" and r["gas"] in ("H2O","CO"):
            key = r["gas"],r["case"]
            assert float(r["min_ess"])>=200 and float(r["peak"])<=.05
            fine[key] = float(ref[key]["update"])+float(r["shift_update"])
    median = {(r["parameter"],r["case"],r["sampling"]):float(r["q50"])
              for r in rows("thermalMarginals") if r["step_K"]=="18.75" and r["model"]=="all"}
    ink = "#19354a"
    plt.rcParams.update({"font.size":10,"text.color":ink,"xtick.color":ink,
                         "ytick.color":ink,"axes.titlecolor":ink,"pdf.fonttype":42})
    fig,(left,right) = plt.subplots(1,2,figsize=(11,6))
    fig.subplots_adjust(left=.24,right=.92,top=.78,bottom=.18,wspace=.27)
    fig.text(.04,.924,"WASP-39 b   /   What do the individual G395H columns add?",size=16,weight="bold")
    fig.text(.04,.86,"Each change compares the same 3,328 Tada columns with 178 means at R = 300. Both fits use the indicated coverage.",size=10)
    labels = ["G395H", "+ SOSS", "+ SOSS + LRS"]
    for ax,title,xlim,ticks in ((left,"Change in ln K",(-1,32),range(0,31,5)),
                               (right,"Median log abundance shift (dex)",(-.025,.416),[0,.1,.2,.3,.4])):
        ax.set_title(title,loc="left",weight="bold",pad=12)
        ax.set(xlim=xlim,ylim=(10.6,-.6),xticks=ticks,yticks=[])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="x",color="#dce4e6",lw=.7)
        ax.axvline(0,color="#96a5b1",lw=1.1)
        for y in (3,7):
            ax.axhline(y,color="#dce4e6",lw=.7)
    for i,(gas,name) in enumerate(zip(("H2O","CO2","CO"),("H₂O","CO₂","CO"))):
        left.text(-.65,4*i+1,name,transform=left.get_yaxis_transform(),va="center",size=14,weight="bold")
        for j,(case,color) in enumerate(zip(("G","GS","GSM"),("#546379","#007e80","#b35415"))):
            key = gas,case
            y = 4*i+j
            left.text(-.055,y,labels[j],transform=left.get_yaxis_transform(),ha="right",va="center",color=color)
            shift = median[gas,case,"N"]-median[gas,case,"B"]
            for ax,a,b,fmt in ((left,float(ref[key]["update"]),fine[key],"+.1f"),
                               (right,float(abund[key]["shift"]),shift,"+.3f")):
                ax.plot([0,b],[y,y],color=color,alpha=.4,lw=1.8)
                ax.plot(a,y,"o",ms=9,mfc="white",mec=color,mew=1.2)
                ax.plot(b,y,"o",ms=5,color=color)
                ax.text(1.02,y,format(b,fmt),transform=ax.get_yaxis_transform(),va="center",color=color,weight="bold")
    fig.text(.04,.078,"Temperature step in opacity tables     ●  18.75 K (labels)      ○  150 K (reference)       Concentric markers indicate similar values.",size=9.5)
    fig.text(.04,.032,"The fine grid uses direct integrals for CO₂ and reweighted changes in ln K for H₂O and CO. Shifts compare full-model medians.",size=9)
    for ext in (".png",".pdf"):
        fig.savefig(out/("overview"+ext),dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot(Path(os.environ.get("W39_JOB",".")))
