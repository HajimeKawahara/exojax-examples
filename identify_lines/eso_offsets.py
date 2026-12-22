"""Translate the fixed NH3 change to alternate withheld CRIRES+ windows."""

import sys

import numpy as np
import pandas as pd

from eso_register import load
from eso_science import C,E,SITE,atmosphere,fit,identity,models,registered
from exojax.utils.information import orthramp_gaussian


def score(d,dx,g,cut,water=False):
    v = d["x"]-C*np.log(SITE)-dx
    keep = d["good"]&(abs(v)<=50.)&(d["tr"]>=cut)
    if keep.sum()<55:
        return
    assert not (keep&d["train"]).any()
    w = d["white"](keep)
    y = d["pred"]
    design = w(np.column_stack([y,v*y/50.,d["shift"]]))
    # Use the same six terrestrial and two gas directions everywhere.
    # Water uncertainties are modeled only at the true site in the main test.
    sim = w(d["control"] if water else d["control"][:,:8])
    r,z = w(d["resid"]),w(g)
    def pad(a):
        return np.pad(a,[(0,128-len(r)),(0,0)][:a.ndim])
    a = orthramp_gaussian(pad(r),pad(design),pad(z[:,None]),np.ones(128),
                          gaussian_modes=pad(sim))
    h,q = float(a["score"][0]),float(a["q"][0])
    return dict(offset=dx,cut=cut,pixels=len(r),h=h,q=q,z=h/np.sqrt(q),amp=h/q,gain=2*h-q,
                opposite=-2*h-q,fixed=z@(2*r-z),mad=d["info"]["mad"],bounds=d["info"]["bounds"])


def run(name,library):
    log = pd.read_csv(E/"eso_split.csv").query("chip==53 and frame>=2")
    ref = pd.read_csv(E/"eso_lsf.csv").query("chip==53")
    ids = identity()
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    data = np.load("data/eso_split.npz")
    x = load(data,log.key.iloc[0])[0]
    sky = atmosphere(x[0]-30.,x[-1]+30.)
    # Compare one site with each placement on the same fit. Interleave four
    # 220 km/s masks spaced by 440 km/s. Neighboring placements overlap.
    offsets = np.arange(-1370,311,10)
    offsets = offsets[abs(offsets)>=140]
    rows = []
    for r in log.itertuples():
        c = ids[r.trace]
        u,f,e,_ = registered(data,r.key,ref)
        spec = np.exp(u/C),None,None,f,e**2
        (grid,base,a),_,_ = models(library,c)
        # Update all other branch lines before testing only the chosen six.
        if "other" in a:
            ref_flux = base+a["other"]
            g = a["all"]-a["other"]
        else:
            ref_flux = base
            g = a["move_pair"]
        for phase in range(0,440,10):
            placements = offsets[offsets%440==phase]
            masks = np.r_[centers,SITE*np.exp(placements/C)]
            modes = {"nh3":a["nh3"],"methane":a["methane"]}
            for dx in np.r_[0,placements]:
                modes[str(dx)] = np.interp(grid-dx,grid,g,left=0.,right=0.)
            d = fit(spec,r.bvc,17. if c=="A" else 20.,sky,(grid,ref_flux,modes),masks,60000.)
            for cut in (.85,.95):
                for dx in np.r_[0,placements]:
                    s = score(d,dx,d["response"][str(dx)],cut)
                    if s:
                        rows.append(dict(frame=r.frame,component=c,phase=phase,**s))
        print(r.key,len(rows),flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(name+"_offsets.csv",index=False,float_format="%.10g")
    # Reduce each component to its median over the four frames, then take
    # the less favorable component. Compare to zero with the same masks.
    group = ["cut","phase","offset","component"]
    four = d.groupby(group).size()
    m = d.groupby(group)[["z","gain","amp","fixed"]].median().loc[four==4]
    paired = m.unstack("component").dropna()
    z = pd.DataFrame({k:paired[k].min(axis=1) for k in m.columns}).reset_index()
    actual = z[z.offset==0].drop(columns="offset")
    q = z[z.offset!=0].merge(actual,on=["cut","phase"],suffixes=("","_target"))
    q.to_csv(name+"_paired.csv",index=False,float_format="%.10g")
    print(q.groupby("cut").size())
    for k in m.columns:
        print(k,(q[k]>=q[k+"_target"]).groupby(q.cut).sum().to_dict())


if __name__=="__main__":
    run(*sys.argv[1:])
