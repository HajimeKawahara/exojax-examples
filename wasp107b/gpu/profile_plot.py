"""Display profile likelihoods at three samplings and report all threshold crossings."""
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

from forecast import read
from spectrum_plot import style, INK, GREEN, BLUE, RED

# Sing et al. (2024), Extended Data Table 2. Central ATMO values only.
ATMO = {"T_mbar_K":482.,"H2O":-1.85,"CO2":-3.33,"CO":-2.70,"CH4":-6.03,"SO2":-5.06}
NAMES = ("Temperature (K)","H₂O","CO₂","CO","CH₄","SO₂")


def path(data):
    w,q,status,_ = data.T
    delta = q-q.min()
    assert np.all(np.diff(w)>0.)
    f = PchipInterpolator(w,delta,extrapolate=False)
    record = dict(best=w[q.argmin()],minimum=q.min(),low=w[0],high=w[-1],
                  converged=bool(np.all(status>0)))
    for level,key in ((1.,"one"),(3.84146,"outer")):
        roots = f.solve(level,extrapolate=False)
        record[key] = [float(r) for r in roots]
        record[key+"_open_low"] = bool(delta[0]<level)
        record[key+"_open_high"] = bool(delta[-1]<level)
    return f,record


def run():
    out = Path(os.environ["MCEG_RESULT"])
    style()
    fig,ax = plt.subplots(2,3,figsize=(11.5,6.2),layout="constrained",sharey=True)
    extra = read("profileExtra/profiles.npz")
    fits = [("Fig. 2 refit","singFits",extra,RED),("528 means","isoMeans",read("profileMeans/profiles.npz"),GREEN),
            ("3,007 columns","isoNative",read("profileNative/profiles.npz"),BLUE)]
    rows = []
    for i,(a,k,title) in enumerate(zip(ax.flat,ATMO,NAMES)):
        a.axhline(1.,color="#AFBBC2",lw=1,ls=":")
        a.axhline(3.84146,color="#80919F",lw=1,ls="--")
        a.axvline(ATMO[k],color=INK,ls=(0,(2,2)),lw=1.25,label="Sing et al. ATMO")
        for label,name,d,col in fits:
            f,stats = path(d[k])
            rows.append(dict(case=name,parameter=k,**stats))
            w = np.linspace(f.x.min(),f.x.max(),500)
            a.plot(w,f(w),color=col,lw=2.,label=label)
            a.scatter(stats["best"],0.,color=col,marker="o",s=20,zorder=4)
            if stats["outer_open_low"]:
                a.scatter([f.x[0]],[f(f.x[0])],marker="<",color=col,s=30)
        if i%3==0:
            a.set_ylabel("Profile Δχ²")
        if i:
            a.set_xlabel("log₁₀ volume mixing ratio")
        else:
            a.set_xlabel("Isothermal temperature (K)")
        a.set_title(title if i else "Temperature")
        a.set(ylim=(-.20,6.35),yticks=[0.,1.,2.,3.,3.84146,5.,6.],yticklabels=["0","1","2","3","3.84","5","6"])
        a.grid(False)
    for tag in ("CO_CO2","CH4_H2O"):
        for _,name,_,_ in fits:
            _,stats = path(extra[name+"_"+tag])
            rows.append(dict(case=name,parameter=tag,**stats))
    handles,labels = ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=4,fontsize=10)
    fig.savefig(out.with_name("profiles.png"))
    with out.with_name("support.csv").open("w") as f:
        table = csv.DictWriter(f,list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    out.write_text(json.dumps(dict(summary="Nonlinear profile crossings. An open boundary prevents a two-sided interval. These are approximate supports.",
        metrics={"converged":dict(value=sum(r["converged"] for r in rows),unit="profile paths")})))


if __name__=="__main__":
    run()
