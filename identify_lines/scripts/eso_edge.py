"""Measure extrapolation and nod sensitivity at the blue edge of chip 31."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from eso_register import load
from rr_science import C,E,atmosphere,fit,sampler


def response(data,r,sky):
    # Estimate the instrumental response on the standard, including the
    # target pixels. Use only this smooth function on the science counts.
    x,y,e,_ = load(data,r.key)
    u,z = sky
    h = 2.*(x-x[15])/(x[2032]-x[15])-1.
    t = np.exp(-np.array([r.water,r.ch4,r.co2,r.dry])@z)
    tr = sampler(x-r.shift-r.slope*h,u,r.R)(t)
    a = y/tr.clip(.1)
    ok = np.isfinite(a+e)&(tr>.65)&(y>0.)
    a /= np.median(a[ok])
    smooth = lambda s:gaussian_filter1d(s.astype(float),25.)
    out = smooth(np.where(ok,a,0.))/smooth(ok).clip(.01)
    assert np.min(out)>.25
    return out


def run(name,tag,chips):
    from eso_science import identity,models,registered
    data = np.load("data/eso_split.npz")
    log = pd.read_csv(E/"eso_split.csv")
    lamps = pd.read_csv(E/"eso_lsf.csv")
    ids = identity()
    sites = pd.read_csv(E/"open.csv").target
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    library = {c:models(tag,c) for c in "AB"}
    rows = []
    for chip in chips:
        z = log[log.chip==chip]
        ref = lamps[lamps.chip==chip]
        x = load(data,z.key.iloc[2])[0]
        sky = atmosphere(x[0]-30.,x[-1]+30.)
        std = z.merge(ref,on=["chip","frame"],validate="m:1",suffixes=("_trace",""))
        flat = {r.nod:response(data,r,sky) for r in std.itertuples()}
        for r in z[z.frame>=2].itertuples():
            u,y,err,_ = registered(data,r.key,ref)
            c = ids[r.trace]
            (grid,f,modes),variants,_ = library[c]
            rv = 17. if c=="A" else 20.
            for model in (["disk","quadratic","atlas_spin"] if tag=="head" else [tag]):
                star = grid,variants.get(model,f),{}
                for kind,degree,guard in [("raw",6,110.),("raw",2,110.),("raw",3,70.),
                                          ("std",1,110.),("std",2,110.),("std",2,70.)]:
                    b = flat[r.nod] if kind=="std" else 1.
                    spec = np.exp(u/C),None,None,y/b,(err/b)**2
                    d = fit(spec,r.bvc,rv,sky,star,centers,60000.,degree,guard)
                    x = d["x"]
                    X = np.polynomial.legendre.legvander(2*(x-x.mean())/np.ptp(x),degree)
                    train = d["train"]
                    pinv = np.linalg.pinv(X[train])
                    for t in sites:
                        v = x-C*np.log(t)
                        win = d["good"]&(abs(v)<=50)
                        if not win.any():
                            continue
                        assert not (win&train).any()
                        use = win&(d["tr"]>=.85)
                        core = use&(abs(v)<=6.)
                        if not core.any():
                            continue
                        a = d["resid"]/(d["tr"].clip(.05)*d["contrast"])
                        rows.append(dict(chip=chip,frame=r.frame,nod=r.nod,component=c,target=t,model=model,
                            response=kind,degree=degree,guard=guard,central=core.sum(),obs=a[core].mean(),
                            median=np.median(a[use]),bluer=(train&(v<0)).sum(),redder=(train&(v>0)).sum(),
                            leverage=np.linalg.norm(X[core].mean(0)@pinv),**d["info"]))
            print(r.key,len(rows),flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(name+"_edge.csv",index=False,float_format="%.10g")
    print(d.groupby(["model","target","response","degree","guard"])[["obs","leverage","mad"]].median().round(4))


if __name__=="__main__":
    name,tag,*chips = sys.argv[1:]
    run(name,tag,list(map(int,chips)))
