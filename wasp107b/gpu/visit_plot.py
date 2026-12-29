"""Plot continuum-free measured signals, frozen forecasts and a shared atmosphere."""
import json
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from forecast import ROOT, read
from observations import inputs
from spectrum_plot import BLUE,GREEN,GRAY,INK,RED,style
from transfer import tables
from transport import continuum,remove
from visits import BANDS,rebin

TITLE = {"SOSS":"NIRISS SOSS 1","MIRI":"MIRI LRS","F322W2":"NIRCam F322W2","F444W":"NIRCam F444W"}


def compact(w,e,values):
    # Display average only. The predictions and statistics use all input centers.
    if len(w)<=150:
        return w,e,values
    _,ix = np.unique(np.floor((w-w.min())/.015),return_inverse=True)
    a = np.eye(ix.max()+1)[ix].T/(e*e)
    a /= a.sum(1)[:,None]
    return a@w,np.linalg.norm(a*e,axis=1),a@values


def run(fit,model):
    style()
    dest = Path(os.environ["MCEG_RESULT"])
    joint = read(fit+"/fits.npz")[model+"_y"]
    n = len(inputs()["wave"])
    fig,ax = plt.subplots(2,2,figsize=(12.1,7.),layout="constrained")
    chi = {}
    for k in BANDS:
        row = [x for x in tables(k) if x[0]=="primary"]
        a = ax.ravel()[list(TITLE).index(k)]
        a.set_title(TITLE[k],fontsize=11)
        if not row:
            a.text(.5,.5,"No eligible primary table",transform=a.transAxes,ha="center")
            continue
        _,_,(edges,y,e) = row[0]
        w = edges.mean(0)
        pred = read("reg"+k+"/predictions.npz")
        x = rebin(pred,edges)[:,:,0]
        uniform = x[:,list(pred["names"]).index("full_uniform")]
        chem = x[:,list(pred["names"]).index("full_sulfurMeans")]
        ys = np.column_stack([y,uniform,chem,joint[n:n+len(w)]])
        n += len(w)
        trend = continuum(w,BANDS[k][2])
        z = remove(trend/e[:,None],ys/e[:,None])
        chi[k] = np.sum((z[:,1:]-z[:,:1])**2,axis=0).tolist()
        w,e,y = compact(w,e,z*e[:,None])
        a.errorbar(w,y[:,0],yerr=e,fmt="o",ms=3.,mec="none",color=GRAY,elinewidth=.75,alpha=.8,label="Measurement")
        for j,c,l in [(1,BLUE,"Native G395H"),(2,RED,"Chemical forecast"),(3,INK,"Joint refit")]:
            a.plot(w,y[:,j],lw=1.75 if j==3 else 1.35,color=c,ls="--" if j==2 else "-",label=l)
    assert n==len(joint)
    for a in ax[:,0]:
        a.set_ylabel("Continuum removed (ppm)")
    for a in ax[1,:]:
        a.set_xlabel("Wavelength (µm)")
    h,lab = next(a.get_legend_handles_labels() for a in ax.ravel() if a.lines)
    fig.suptitle("Predicting other transits from G395H",fontsize=16,weight="bold",ha="left",x=.061)
    fig.legend(h,lab,loc="upper right",ncol=4,bbox_to_anchor=(.995,1.003))
    fig.savefig(dest.with_name("visits.png"))
    dest.with_name("costs.json").write_text(json.dumps(chi,indent=2))
    dest.write_text(json.dumps(dict(summary="Primary visit data and predicted residuals after identical continuum removal. All measured centers shown.",metrics={k:dict(value=v[-1],unit="chi2") for k,v in chi.items()})))


if __name__=="__main__":
    run(*sys.argv[1:])
