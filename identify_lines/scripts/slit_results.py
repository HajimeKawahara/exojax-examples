"""Compare masked extractions on identical 2018 spectral samples and nights."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
REF = {79:"dualLabK79",81:"dual81",83:"dualHotNH83",110:"dualCellMask"}
MASKS = ("rowCut","nearMask")


def samples(name):
    def read(k):
        d = pd.read_csv(E/f"{name}_{k}.csv")
        return d[(d.tag=="rrSlit")&~d.civil.isin([20180428,20180506])]
    z = read("profiles").merge(read("fits")[["file","rv"]],on="file",validate="many_to_one")
    # The fitted RV varies with extraction. Adding it back recovers the
    # input log wavelength plus BVC relative to each target.
    z["x"] = z.v+z.rv
    return z[z.tr>=.85].sort_values("x")


def match(m,kind):
    name = "rowFit110" if m==110 and kind=="rowCut" else kind+str(m)
    a,b = samples(REF[m]),samples(name)
    keys = ["file","component","target"]
    d = pd.merge_asof(a,b[keys+["x","residual","v"]],on="x",by=keys,
                      direction="nearest",tolerance=.001,suffixes=("","_mask"))
    d = d.dropna(subset=["residual_mask"])
    d["delta"] = d.residual_mask-d.residual
    rows = []
    for (file,c,t),z in d.groupby(keys):
        core = z[z.v.abs()<=6.]
        wings = z[z.v.abs().between(30.,50.)]
        if len(core)<2:
            continue
        rows.append(dict(order=m,mask=kind,file=file,civil=z.civil.iloc[0],component=c,
                         target=t,pixels=len(core),original=core.residual.mean(),
                         corrected=core.residual_mask.mean(),delta=core.delta.mean(),
                         wing_delta=wings.delta.median(),rv_delta=(z.v-z.v_mask).median()))
    return pd.DataFrame(rows),d


def plot(profiles):
    raw = pd.read_csv(E/"slit_pixels.csv")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#9b9b9b")
    fig,axes = plt.subplots(2,2,figsize=(10,6.3),layout="constrained")
    for j,(m,t) in enumerate([(83,2.14736),(110,1.62739)]):
        z = raw[(raw.order==m)&~raw.discovery&raw.row.between(31,70)]
        p = z.pivot(index="row",columns="pixel",values="flux")
        z = z.pivot(index="row",columns="pixel",values="invalid")
        a = axes[0,j]
        x = p.columns.to_numpy()
        y = p.index.to_numpy()
        im = a.pcolormesh(x,y,p,cmap=cmap,vmin=.8,vmax=1.2,shading="nearest")
        if z.values.max()>=11:
            a.contour(x,y,z,levels=[10.5],colors="k",linewidths=1.)
        a.axhline(58.,color="k",ls=":",lw=.7)
        a.set(title=f"{t:.5f} µm    ·    Order {m}",xlabel="Rectified column")
        a.ticklabel_format(useOffset=False,axis="x")
        a.text(x[0]+1,59.5,"A",fontsize=10)
        a.text(x[0]+1,40.5,"B",fontsize=10)
        a = axes[1,j]
        for k,col,lab,color in [("rowCut","residual","Original","#3b4250"),
                                ("rowCut","residual_mask","Fixed rows excluded","#b83613"),
                                ("nearMask","residual_mask","Near gaps excluded","#087d86")]:
            d = profiles[m,k]
            d = d[(d.component=="A")&(d.target==t)&(d.v.abs()<50)]
            med = d.groupby(["civil",np.rint(d.v/3.)*3])[col].median().unstack()
            p = med.median().where(med.count()>=6)
            a.plot(p.index,p*100,color=color,label=lab,lw=1.8)
        a.axhline(0.,color=".5",lw=.6)
        a.axvspan(-6,6,color=".5",alpha=.09)
        a.set(xlabel="Velocity relative to Table 4 (km/s)",xlim=(-50,50))
        a.grid(axis="y",alpha=.2)
    axes[0,0].set_ylabel("Rectified spatial row")
    axes[1,0].set_ylabel("A residual (%)")
    axes[1,0].legend(fontsize=8,frameon=False)
    fig.colorbar(im,ax=axes[0],label="Flux / local row median",shrink=.9)
    fig.savefig("slit_test.pdf")
    plt.close(fig)


if __name__=="__main__":
    results,profiles = [],{}
    for m in REF:
        for k in MASKS:
            d,profiles[m,k] = match(m,k)
            results.append(d)
    a = pd.concat(results)
    assert a.civil.nunique()==12 and a.file.nunique()==44
    a.to_csv("slit_test.csv",index=False,float_format="%.10g")
    plot(profiles)
