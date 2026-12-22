"""Test methane opacity groups defined using laboratory frequencies alone."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from hot_lab import C,laboratory,near,partition,strengths,weak
from trace_opacity import absorption,read


def groups(d):
    # A center match is a blend test, not a quantum assignment. Require
    # measured Q2 or Q3 entries at three different temperatures.
    lab = laboratory()
    lab = lab[lab.Q.isin(["2","3"])]
    centers = [g.sigma.to_numpy() for _,g in lab.groupby("T")]
    pf = partition("data/exomol/12C-1H4__MM")
    s = strengths(1300.,d.A.values,d.g.values,d.nu.values,d.el.values,pf)
    a = d[s>=1.e-23].copy()
    a["s1300"] = s[a.index]
    a["class"] = np.select([a.unc<=.01,a.unc<=.03],["precise","border"],"loose")
    rows = []
    for shift in .05*np.arange(-20,21):
        count = np.sum([near(a.nu.to_numpy()+shift,x)<=.01 for x in centers],axis=0)
        if shift==0.:
            a["temps"] = count
        for label,g in a.assign(found=count>=3).groupby("class"):
            rows.append(dict(shift=shift,group=label,lines=len(g),matches=g.found.sum(),
                             weight=g.s1300[g.found].sum()/g.s1300.sum()))
    print(a.groupby("class").temps.agg(["size","mean"]),flush=True)
    a.to_csv("hot_strong.csv",index=False,float_format="%.12g")
    pd.DataFrame(rows).to_csv("hot_offsets.csv",index=False,float_format="%.10g")
    return a


def build(c,d,a):
    z = dict(np.load(f"data/slabMM_{c}_layers.npz"))
    h = dict(np.load(f"data/condMM_{c}.npz"))
    mm = dict(np.load(f"data/slabMM_{c}.npz"))
    x,t,p,spin,q,units = (z[k] for k in ("grid","temp","pressure","spin","vmr","units"))
    grid = C*np.log(1.e4/x[::-1])
    np.testing.assert_allclose(h["grid"],grid)
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,spin)
    def emit(dx):
        tau = z["opacity"]+dx
        assert tau.min()>=0.
        return integrate(np.asarray(art.run_intensity(tau,t)),kernel)[::-1]
    ref = emit(0.)
    scale = np.quantile(ref,.8)
    np.testing.assert_allclose(ref/scale,mm["flux"],atol=1.e-10)
    norm = np.quantile(h["flux"]+h["switch"],.8)
    out = {k:v/norm for k,v in h.items() if k.startswith("blend_")}
    out.update(grid=grid,flux=ref/scale,mix=(h["mix_switch"]-h["switch"])/norm,
               no_ch4=mm["no_ch4"],HITEMP=-h["switch"]/norm)
    o = SimpleNamespace(grid=x,bg=dict(temp=t,pressure=p,h2=.85),units=units)
    def opacity(df,table=None):
        return q[5]*absorption(o,"CH4",df,table=table)
    u = a[a.unc>.01]
    seen = opacity(u[u.temps>=3])
    missed = opacity(u[u.temps<3])
    accurate = opacity(d[d.unc<=.01])
    bins,table,_ = weak([42,43,44])
    faint = opacity(bins,lambda v:table(np.clip(v,750.,2000.)))
    total = z["ch4"]
    # The common MODIT width mesh changes slightly between subsets.
    # Check both the excess depth and the effect on the emergent spectrum.
    rest = total-accurate-seen-missed-faint
    excess = -np.minimum(rest,0.)
    loss = abs(emit(excess)-ref).max()/scale
    assert loss<1.e-4,loss
    parts = dict(precise=accurate,seen=seen,missed=missed,weak=faint,
                 other=total-accurate,small=rest.clip(0.),unseen=total-accurate-seen)
    rows = []
    for k,part in parts.items():
        out["no_"+k] = (emit(-np.clip(part,0.,total))-ref)/scale
        row = dict(component=c,group=k,clip_loss=loss,peak=abs(out["no_"+k]).max())
        for temp in (900,1300,1800):
            i = np.argmin(abs(t-temp))
            row["fraction"+str(temp)] = part[i].sum()/total[i].sum()
        rows.append(row)
    print(c,loss,flush=True)
    np.savez_compressed("condHot_"+c+".npz",**out)
    return rows


if __name__=="__main__":
    x = np.r_[np.load("data/slabMM_A_layers.npz")["grid"][0],
              np.load("data/slabMM_B_layers.npz")["grid"][-1]]
    d = read("CH4",x)
    a = groups(d)
    rows = [r for c in "AB" for r in build(c,d,a)]
    pd.DataFrame(rows).to_csv("hot_opacity.csv",index=False,float_format="%.11g")
