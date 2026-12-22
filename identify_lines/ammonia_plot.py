"""Show the unscaled NH3 prediction and the observed residual, including offsets."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ammonia_family import C,SITE,UPPER

E = Path("mceg/evidence")
obs,model = "#243b52","#be4827"
ig = pd.read_csv(E/"familyNH3_profiles.csv")
cr = pd.read_csv(E/"ammonia_eso_profiles.csv").query("proposal=='six'")
t6 = pd.read_csv(E/"source_profiles.csv").query("version=='old' and target==@SITE")
d = pd.read_csv(E/"ammonia_hitran.csv").query("family and u in @UPPER")
assert len(d)==6 and abs(d.current-d.wav).max()<.0005

fig,axes = plt.subplots(7,2,figsize=(10,11),sharex=True,sharey="row",
                        gridspec_kw={"height_ratios":[.65,1,1,1,1,1,1]})
fig.subplots_adjust(left=.11,bottom=.13,right=.97,top=.88,hspace=.24,wspace=.08)
fig.text(.11,.961,"Ammonia at 2.18466 µm",weight="bold",fontsize=18,color=obs)
fig.text(.11,.935,"CoYuTe 2020 to 2025     /     Shaded band within 6 km/s of the Table 4 wavelength",fontsize=10)
for col,m in enumerate([81,82]):
    ax = axes[0,col]
    ax.set_title(f"Order {m}",weight="bold",color=obs,loc="left",fontsize=12)
    for i,r in enumerate(d.sort_values("old",ascending=False).itertuples()):
        x,y = C*np.log(1.e4/SITE/np.array([r.old,r.current]))
        ax.plot([x,y],[5-i,5-i],lw=1,color="#7f8994")
        ax.plot(x,5-i,"o",ms=4,mfc="white",mec=obs)
        ax.plot(y,5-i,"o",ms=2+2*np.sqrt(r.s1300*1e21),color=model)
    ax.set(ylim=(-.6,5.6),yticks=[])
    if col==0:
        ax.set_ylabel("Six R lines",fontsize=9,labelpad=18)
    def plot(i,name,x,r,g):
        a = axes[i,col]
        a.axhline(0,color="#8493a1",lw=.7,zorder=0)
        a.plot(x,100*r,"o-",ms=2.3,lw=1.1,color=obs,label="Data − reference")
        a.plot(x,100*g,lw=2,color=model,label="Predicted flux change")
        if not col:
            a.set_ylabel(name,fontsize=9,rotation=0,ha="right",va="center",labelpad=8)
    for i,c in enumerate("AB",1):
        z = ig.query("component==@c and order==@m and abs(v)<=50")
        plot(i,"IGRINS\n"+c,z.v,(z.y-z.ref).where(z.good),z.site)
    for i,n in enumerate([59945,59946],3):
        z = cr.query("order==@m and night==@n and standard!=25")
        plot(i,f"CRIRES+\nJan {i-2}",z.v,z.residual.where(z.standard_flux>=.85),z.response)
    for i,t in enumerate([1000,1100],5):
        z = t6.query("order==@m and teff==@t")
        plot(i,f"T6\n{t} K",z.v,z.y-z.ref,z.delta)
    for a in axes[:,col]:
        a.spines[:].set_visible(False)
        a.axvspan(-6,6,fc="#eeeae1",zorder=-1)
        a.set_xlim(-52,60)
        a.tick_params(labelsize=8,length=0)
        a.grid(axis="x",color="#e2e8ed",lw=.65,zorder=-2)
    axes[-1,col].set_xlabel("Stellar velocity offset (km/s)",fontsize=9)
fig.legend(*axes[1,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.98,.991),
           ncol=2,frameon=False,fontsize=9)
fig.text(.11,.069,"Flux in percent of normalized units, with no local rescaling. Open and filled circles mark old and updated positions.",fontsize=9)
fig.text(.11,.05,"IGRINS uses the published reference. CRIRES+ uses a fitted A/B mixture with standard flux ≥ 0.85 on 1–2 Jan 2023.",fontsize=9)
fig.text(.11,.031,"The top four spectra test six lines. T6 tests the full list with two reference temperatures. Repeated views share data.",fontsize=9)
for ext in ["pdf","png"]:
    fig.savefig("nh3."+ext,dpi=180,**({"metadata":{"CreationDate":None}} if ext=="pdf" else {}))
