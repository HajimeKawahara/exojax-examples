"""Repeat each proposed displacement on nearby lines with reliable frequencies."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import BASE,C,partition,strengths,water
from narrow import E,iron
from stellar import GRID,VMR,compare,cross_sections,parameters,sky,sky_offset,spectra
from opacity import xs

T,P = 2600.,.5
PROBES = {
    "K":(48,276896,295303,-.14), "H":(56,276896,245893,-.14),
    "R":(43,426250,395348,.1487697384), "S":(43,444245,426221,.1487697384),
    "A":(55,289313,258019,.324445), "B":(56,282830,263933,-.168055),
    "C":(57,351571,320256,-.24),
}


def sites(key):
    b,u,l,delta = PROBES[key]
    # Join neighboring blocks for lines close to the file boundary.
    d = pd.concat([water(j,1.e-26) for j in (b-1,b,b+1) if j!=54],ignore_index=True)
    # Use measured neighbors on both sides of the trial. For the five-term
    # chain the reference line also includes the W2024 upper energy.
    linked = (d.degree>=6)&(d.error<.003)
    d["ref"] = d.nu+(d.du-d.dl).where((d.degree>=2)&(d.error<.01),0.)
    probe = (d.u==u)&(d.l==l)
    if key not in ("R","S"):
        d.loc[probe,"ref"] = d.nu[probe]-d.dl[probe]
    d["hot"] = 1.e22*strengths(T,d.A.values,d.g.values,d.nu.values,d.el.values,partition(BASE))
    target = d[probe].iloc[0]
    v = C*np.log(d.ref/target.ref)
    guards = np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,1.e4/target.ref]
    ok = linked&(abs(v)<1600.)&(d.el>3500.)&d.hot.between(.4*target.hot,2.5*target.hot)
    for t in guards:
        ok &= abs(C*np.log(d.ref*t/1.e4))>90.
    candidates = d[ok|probe].copy()
    candidates["fraction"] = [d.hot[i]/d.hot[abs(v-v[i])<4.].sum() for i in candidates.index]
    f = candidates.loc[probe,"fraction"].item()
    diff = abs(np.log(candidates.hot/target.hot))+abs(candidates.el-target.el)/7500.
    diff += abs(candidates.fraction-f)+abs(v.loc[candidates.index])/3200.
    keep = []
    for i in diff.sort_values().index:
        if all(abs(v[i]-v[j])>50. and d.u[i]!=d.u[j] for j in keep):
            keep.append(i)
        if len(keep)==17:
            break
    a = candidates.loc[keep].copy()
    a["test"] = (a.u==u)&(a.l==l)
    assert a.test.sum()==1 and len(a)>=9
    a["target"] = 1.e4/(a.ref+.5*delta)
    return a,delta,guards


def models(r,delta):
    line = pd.DataFrame([r._asdict()])
    base,co,_ = cross_sections(r.target,line,T,P,variants={})
    x = 1.e4/r.target*np.exp(-GRID[::-1]/C)
    def opacity(nu,dl):
        a = line.assign(nu=nu,el=line.el+dl)
        return 1.e22*xs(x,a,BASE,np.array([T]),np.array([P]))[0,::-1]
    omitted = base-opacity(r.nu,0.)
    assert omitted.min()>-1.e-10
    # Use the same background, fit and projected data when varying the center.
    old = omitted+opacity(r.ref,r.dl)
    options = dict(proposal=omitted+opacity(r.ref+delta,r.dl),omit=omitted)
    grid = np.arange(-38,39,2)/100.
    options.update({str(i):omitted+opacity(r.ref+value,r.dl) for i,value in enumerate(grid)})
    return (old,co,options),grid


def run(key):
    chosen,delta,guards = sites(key)
    h = chosen.target.iloc[0]<2.
    regs = ("dwarfs","moreDwarfs","otherDwarfs") if h else ("kDwarfs",)
    stars = []
    for name in regs:
        for r in pd.read_csv(E/f"{name}.csv").itertuples():
            if r.water_contrast>4 and max(abs(r.odd-r.water),abs(r.even-r.water))<=2.:
                stars.append((r,list(spectra(Path("data")/r.filename))))
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    pieces = []
    for r in chosen.itertuples():
        bank,grid = models(r,delta)
        feh = iron(r.target,T,P)[0] if h else None
        cache = {}
        out = [],[],[]
        centers = np.r_[guards,r.target]
        for star,data in stars:
            for piece in data:
                if not piece[1][0]<C*np.log(r.target)+star.rv<piece[1][-1]:
                    continue
                k = sky_offset(star.filename,star.rv)
                if k not in cache:
                    cache[k] = sky(r.target,params,k)
                compare(star,piece,r.target,bank,cache[k],centers,out,k,feh)
        print(r.u,r.l,r.test,len(out[2]),flush=True)
        if not out[2]:
            continue
        table = pd.DataFrame(out[1])
        table["shift"] = table.variant.map({str(i):x for i,x in enumerate(grid)})
        sample = pd.concat(out[2])
        ids = ["filename","chip"]
        fit = pd.DataFrame(out[0])[ids+["rv_shift","blur","noise"]]
        for col,nu in [("before",r.ref),("after",r.ref+delta)]:
            v = C*np.log(1.e4/(r.target*nu))
            cover = sample[sample.core&(abs(sample.v-v)<3.)].groupby(ids).size()
            fit = fit.merge(cover.rename(col),how="left",on=ids)
        pieces.append(table.merge(fit,on=ids,validate="m:1"))
    return chosen,pd.concat(pieces,ignore_index=True)


if __name__=="__main__":
    name,key = sys.argv[1:]
    sites_used,table = run(key)
    sites_used.to_csv(name+"_lines.csv",index=False,float_format="%.12g")
    table.to_csv(name+"_scores.csv",index=False,float_format="%.10g")
