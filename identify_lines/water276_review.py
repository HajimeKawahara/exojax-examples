"""Summarize the independent checks on water 276896 and the 2.07405 µm blend."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from frequency_review import E,scores

INK,BLUE,GOLD,GRAY = "#1a3346","#007b75","#b65b19","#81909a"
C = 299792.458


def transfer():
    for extraction in ("RR","Dual"):
        for order in ("72","77","86","101","T101"):
            name = f"w{extraction}{order}"
            s = pd.read_csv(E/f"{name}_scores.csv").query("scale==1 and central>=2")
            v = pd.read_csv(E/f"{name}_profiles.csv")
            if extraction=="Dual":
                s = s[s.tag=="rrSlit"]
            dv = C*.07*v.target/1.e4
            for cut,g in s.groupby("cut"):
                # Require both frequencies and the midpoint in every spectrum.
                for offset in (-dv,dv):
                    n = v[(v.tr>=cut)&(abs(v.v-offset)<6.)].groupby("file").size()
                    g = g[g.file.isin(n[n>=2].index)]
                if not len(g):
                    continue
                z = g.groupby(["civil","proposal"]).projected.median().unstack()
                a = g[g.proposal=="proposal"]
                yield dict(source=name,cut=cut,dates=len(z),profiles=len(a),
                    improved=(z.proposal>z.unchanged).sum(),over_omit=(z.proposal>z.omit).sum(),
                    over_reverse=(z.proposal>z.reverse).sum(),over_strong=(z.proposal>z.strong).sum(),
                    gain=(z.proposal-z.unchanged).median(),q=a.q.median())


def blend(name):
    s = pd.read_csv(E/f"{name}W276_scores.csv").query("central>=2")
    ids = ["civil"]
    if name=="dual":
        s = s[s.tag=="rrSlit"]
    if name=="eso":
        ids = ["frame","component"]
        s = s.query("method=='dual' and power==60000")
    for cut,part in s.groupby("cut"):
        g = part.groupby(ids+["proposal"]).median(numeric_only=True)
        z = g.projected.unstack()
        a = g.xs("move",level="proposal")
        yield dict(source=name,cut=cut,units=len(a),obs=a.obs.median(),change=a.change.median(),
            shift=(z.move>0).sum(),over_omit=(z.move>z.omit).sum(),
            sulfur=(z.move>z.move_drop).sum(),over_balance=(z.move>z.balanced_move_drop).sum(),
            extra=(z.move-z.move_drop).median(),balanced=(z.move-z.balanced_move_drop).median())


def figure():
    fig,axes = plt.subplots(3,2,figsize=(10,9.5))
    fig.subplots_adjust(hspace=.74,wspace=.24,left=.09,right=.97,top=.88,bottom=.10)
    fig.text(.09,.957,"Two transitions from water level 276896",fontsize=18,color=INK,weight="bold")
    fig.text(.09,.925,"A shared displacement in narrow spectra and a blended K-band feature in Luhman 16",
             color=INK,fontsize=11)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color(GRAY)
        ax.axhline(0.,color=GRAY,lw=.7)
        ax.tick_params(colors=INK,labelsize=9)
    for j,(key,tag,label) in enumerate([("H","osH","1.769571"),("K","osCenter","2.074050")]):
        a,_,z = scores(key)
        r = a[a.test].iloc[0]
        p = pd.read_csv(E/f"{tag}_profiles.csv").query("u==276896 and spectrum==92")
        g = pd.read_csv(E/f"{tag}_scores.csv").query("u==276896 and spectrum==92 and temp==3000")
        assert g.trial[g.gain.idxmax()]==-.14 and g.l.iloc[0]==r.l
        ax = axes[0,j]
        x = p.x-r.ref
        ax.scatter(x,100*(p.y-p.omit),color=INK,s=9,label="1992 umbra")
        for k,col,title in [("old",GOLD,"Original"),("peak",BLUE,"Shifted")]:
            gaps = np.flatnonzero(np.diff(x)>.02)+1
            ax.plot(np.insert(x.to_numpy(),gaps,np.nan),np.insert(100.*(p[k]-p.omit).to_numpy(),gaps,np.nan),
                    color=col,lw=2,label=title)
        ax.set(xlim=(-.36,.29),ylim=(-8,7),xlabel="Wavenumber from reference (cm⁻¹)")
        ax.set_title(f"{key} band   {label} µm    •    lower level {r.l}",loc="left",color=INK,fontsize=11)
        ax = axes[1,j]
        ids = a[~a.test&a.usable].set_index(["test","u","l"]).index
        c = z.loc[ids]
        x = z.columns.to_numpy()
        ax.fill_between(x,c.quantile(.25),c.quantile(.75),color=GRAY,alpha=.2)
        ax.plot(x,c.median(),color=GRAY,label="Control median and IQR")
        ax.plot(x,z.loc[True].iloc[0],color=BLUE,lw=2,label="Candidate")
        ax.axvline(-.14,color=GOLD,ls="--",lw=1.3,label="Umbral shift")
        ax.set(xlim=(-.38,.38),xlabel="Trial energy change (cm⁻¹)")
        ax.set_title(f"{r.stars} comparison stars   •   {len(c)} control lines",loc="left",color=INK,fontsize=11)
        ax = axes[2,j]
        name = ["rr","eso"][j]
        a = pd.read_csv(E/f"{name}W276_profiles.csv").query("tr>=.85 and abs(v)<=39").copy()
        if j:
            a = a.query("method=='dual' and power==60000").copy()
            ids = ["component","frame"]
        else:
            g = pd.read_csv(E/"rrW276_scores.csv").query("cut==.85 and central>=2")
            a = a[a.file.isin(g.file)].copy()
            ids = ["civil"]
        a["bin"] = (a.v/6.).round()*6.
        for k,col,title in [("residual",INK,"Data"),("move_drop",GOLD,"H₂O shift"),("move",BLUE,"Shift and H₂S")]:
            a["delta"] = 100.*(a[k]-a.old_drop)
            b = a.groupby(ids+["bin"]).delta.median().unstack(ids).reindex(np.arange(-36,37,6))
            y = b.median(axis=1).where(b.count(axis=1)>=2)
            ax.plot(y.index,y,"o-" if k=="residual" else "-",color=col,ms=4,lw=1.5,label=title)
        ax.set(xlim=(-38,38),xlabel="Velocity from 2.07405 µm (km/s)")
        ax.set_title(["IGRINS   •   daily medians","CRIRES+   •   resolved traces"][j],loc="left",color=INK,fontsize=11)
    for ax,title in zip(axes[:,0],["Flux above omission (%)","Median projected gain","Flux difference (%)"]):
        ax.set_ylabel(title)
    for ax in axes[:,1]:
        y0,y1 = ax.get_ylim()
        ax.set_ylim(y0,y1+.22*(y1-y0))
        ax.legend(frameon=False,fontsize=8,ncol=3,loc="upper right",handlelength=1.5,columnspacing=1.)
    fig.text(.09,.026,"Bottom panels use a common model with the original water position and no H₂S quartet. "
             "Only transmission ≥ 0.85 enters.",color=INK,fontsize=9)
    fig.savefig("water276.pdf",metadata={"CreationDate":None})


if __name__=="__main__":
    pd.DataFrame(transfer()).to_csv("water276_transfer.csv",index=False,float_format="%.8g")
    data = pd.DataFrame(r for name in ["rr","std","dual","eso"] for r in blend(name))
    data.to_csv("water276_blend.csv",index=False,float_format="%.8g")
    figure()
