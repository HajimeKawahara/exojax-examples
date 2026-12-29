"""Expose the full numerical prediction, separating stellar and calibration terms."""
import csv
import json
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from observations import total
from passbands import U, arrays, layout, WINDOWS
from solve import contamination, best

DARK,INK,BLUE,RED,GOLD = "#142e3f","#546575","#087975","#c4502c","#f2d598"
ORDER = ("SOSS","F322W2","G395H","F444W","MIRI")


def observations():
    g,y,_,external = arrays()
    cov = total(g,"correlated",step=0.)
    return {"G395H":(g["wave"],y,np.sqrt(cov.diagonal())),
            **{k:(e.mean(0),d,s) for k,(e,d,s) in external.items() if k in ORDER}}


def assemble(job,audit,view,tag,norm):
    cal = json.loads((U/norm/"scores.json").read_text())["/".join((job,audit,view,tag))]["calibration"]
    s = best(job,view+tag)
    factor = contamination(s.p,3400)
    tables = {}
    for k,(w,y,sd) in observations().items():
        ix = layout()[0][k]
        planet = s.y[ix]/factor[ix]
        star = s.y[ix]-planet
        correction = np.asarray(cal[k]["correction"])
        model = s.y[ix]+correction
        np.testing.assert_allclose(planet+star+correction,model,rtol=0.,atol=1.e-8)
        tables[k] = np.column_stack([w,y,sd,planet,star,correction,model,y-model])
    assert sum(map(len,tables.values()))==3365
    return tables


def panel(ax,k,tab):
    left,right = ax
    w,y,sd,planet,star,cal,model,residual = tab.T
    sep = lambda t: [t<=3.77,t>3.77] if k=="G395H" else [np.ones(len(t),bool)]
    for a in ax:
        for x0,x1 in WINDOWS.get(k,[]):
            a.axvspan(x0,x1,color=GOLD,alpha=.40,lw=0)
        if k=="MIRI":
            a.axvspan(12.,13.79,color=INK,alpha=.09,lw=0)
        a.grid(True,axis="y",lw=.6,color="#dce6ea")
        a.set_axisbelow(True)
        a.set_xlim(w.min()-.025*np.ptp(w),w.max()+.025*np.ptp(w))
        a.spines[["top","right","left"]].set_visible(False)
        a.spines["bottom"].set_color("#cdd9df")
        a.tick_params(colors=INK,width=.5,length=2,pad=3)
    right.axhline(0,color=INK,lw=.8)
    for sign in (-1,1):
        right.axhline(3*sign,color=RED,alpha=.5,lw=.9,ls=":")
    right.scatter(w,residual/sd,s=3 if k=="G395H" else 12,color=DARK,
                  alpha=.47 if k=="G395H" else .82,lw=0)
    right.set_ylim(-max(4.5,np.max(abs(residual/sd))*1.12),max(4.5,np.max(abs(residual/sd))*1.12))
    if k=="G395H":
        g = arrays()[0]
        b = g["b"]
        cov = total(g,"correlated",step=0.)
        w,y,sd,planet,model = (g["bwave"],b@y,np.sqrt(np.diag(b@cov@b.T)),b@planet,b@model)
        left.axvspan(3.718,3.823,color=INK,alpha=.09,lw=0)
    left.errorbar(w,y,yerr=sd,fmt=".",color=DARK,ecolor="#9badb8",ms=2.1 if k=="G395H" else 4,
                  lw=.75,alpha=.82,zorder=2)
    for ix in sep(w):
        left.plot(w[ix],planet[ix],color=BLUE,ls="--",lw=1.3)
        left.plot(w[ix],model[ix],color=RED,lw=1.4,zorder=3)
    left.set_title(k+"   ·   "+f"{len(tab):,} channels",loc="left",fontsize=10,
                   color=DARK,fontweight="bold",pad=4)
    left.ticklabel_format(axis="y",useOffset=False,style="plain")


def plot(tables,path,law):
    plt.rcParams.update({"font.size":8.5,"font.family":"DejaVu Sans","axes.labelcolor":INK})
    fig,axes = plt.subplots(5,2,figsize=(12.6,11.6),gridspec_kw={"width_ratios":[1.76,1.]})
    fig.subplots_adjust(left=.077,right=.98,top=.876,bottom=.092,hspace=.57,wspace=.13)
    for ax,k in zip(axes,ORDER):
        panel(ax,k,tables[k])
    fig.text(.077,.953,"WASP-107 b   /   Five transits with a shared atmosphere",fontsize=18,
             fontweight="bold",color=DARK)
    for x,label in zip([.077,.674],["Transit depth (ppm)","Residual / channel uncertainty"]):
        fig.text(x,.907,label,fontsize=11,color=INK,fontweight="bold")
    lines = [Line2D([],[],color=DARK,ls="",marker=".",ms=6),
             Line2D([],[],color=BLUE,ls="--"),Line2D([],[],color=RED)]
    fig.legend(lines,["Data","Planet alone","With stellar and calibration terms"],loc="upper left",
               bbox_to_anchor=(.244,.927),ncol=3,frameon=False,handlelength=2.,columnspacing=1.25)
    for ax in axes[-1]:
        ax.set_xlabel("Wavelength (µm)",labelpad=4)
    fig.text(.077,.034,law+" covariance   ·   G395H depths use 528 means for display. Its residuals show all 3,020 columns. Orange marks earlier discrepancies.",color=INK)
    fig.text(.077,.018,"Error bars use per-channel uncertainties before the external noise increase. Residuals retain correlations. Grey marks the detector gap or MIRI beyond 12 µm.",color=INK)
    fig.savefig(path,dpi=175)
    plt.close(fig)


def run(law="Edge",source="",tag="CS2+loss285+limited"):
    names = ("uCrossLaw","uCrossCheck","uCrossNorm") if law in ("Mix","Red") else ("uWide","uWideCheck","uFullNorm")
    if source:
        names = source,source+"Check",source+"Norm"
    else:
        assert law in ("Edge","Transfer","Mix","Red")
    out = Path(os.environ["MCEG_RESULT"])
    table = assemble(*names[:2],"noise"+law+"-full",tag,names[2])
    with out.with_name("channels.csv").open("w") as fp:
        w = csv.writer(fp)
        w.writerow(["instrument","micron","data_ppm","sd_ppm","planet_ppm","stellar_change_ppm",
                    "calibration_ppm","model_ppm","residual_ppm"])
        for k in ORDER:
            w.writerows([[k,*row] for row in table[k]])
    plot(table,out.with_name("spectrum.png"),law)
    out.write_text(json.dumps(dict(summary="All 3,365 released channels of the full "+law+" "+tag+" fit, with stellar effects and additive calibration reported separately.")))


if __name__=="__main__":
    run(*sys.argv[1:])
