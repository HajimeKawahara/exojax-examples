"""Predict BT2 wings at unseen sites using only the lower rotation and temperature."""

from pathlib import Path

import numpy as np
import pandas as pd

from bt2_cluster import profile
from catalog import BASE
from opacity import widths

E = Path("mceg/evidence")


def standard(j,l,t):
    def width(gas):
        a,n = widths(BASE,gas)[:,j,l]
        return a*(296./t)**n
    return .85*width("H2")+.15*width("He")


def training(d):
    a = d[d.stable].drop_duplicates(["site","T","key"]).copy()
    a["gamma"] = a.factor*standard(a.jl.values,a.ju.values,a["T"].values)
    # Count overlapping profiles together, using one estimate per 10 cm-1 bin.
    a["block"] = np.rint(1000./a.site).astype(int)
    return a


def reference(a,site,mode):
    if mode=="band":
        other = a[(a.site>1.9)!=(site>1.9)]
    else:
        other = a[abs(1.e4/site-1.e4/a.site)>100.]
    d = other.groupby(["jl","T","block"]).gamma.median().groupby(["jl","T"])
    r = d.agg(["median","size","std"]).reset_index()
    return r[r["size"]>=3].assign(site=site,method=mode)


def test(z,d,ref):
    site,t = d.iloc[0][["site","T"]]
    nu,s = d.nu.values,d.S.values
    from exojax.database.core.broadening import doppler_sigma
    from opacity import MASS
    b = np.asarray(doppler_sigma(nu,t,MASS[BASE]))
    g = standard(d.jl.values,d.ju.values,t)
    mask = abs(z["nu"]-1.e4/site)<2.8
    x,p = z["nu"][mask],z["P"]
    y = z["xs"][np.flatnonzero(z["T"]==t).item()][:,mask]
    use = abs(x-1.e4/site)<1.5
    # At 0.001 bar the unknown weaker lines are already Doppler broadened.
    cloud = y[0]-profile(x,p[0],nu,s,b,g,True)[0].sum(1)
    freq = 2*np.pi*np.fft.rfftfreq(len(x),.01)
    wide = np.average(g,weights=s)
    row = dict(site=site,T=t)
    cases = dict(native=g,local=g*d.factor.values)
    for k in ("far","band"):
        source = ref[(ref.method==k)&(ref["T"]==t)].set_index("jl")["median"]
        v = d.jl.map(source).values
        row["coverage_"+k] = s[np.isfinite(v)].sum()/s.sum()
        cases[k] = np.where(np.isfinite(v),v,g)
    for scale in (.75,1.,1.25):
        decay = np.exp(-freq*wide*scale*(p[3]-p[0]))
        target = y[3,use]-np.fft.irfft(np.fft.rfft(cloud)*decay,n=len(x))[use]
        for k,h in cases.items():
            change = profile(x[use],p[3],nu,s,b,h,True)[0].sum(1)
            row[k+str(int(100*scale))] = np.linalg.norm(target-change)/np.linalg.norm(y[3,use])
    return row


if __name__=="__main__":
    d = pd.concat(pd.read_csv(f) for f in sorted(E.glob("cluster*_fits.csv")))
    a = training(d)
    grid = dict(np.load("data/bt2_grid.npz"))
    refs,stats = [],[]
    for site,b in d.groupby("site"):
        bank = pd.concat(reference(a,site,k) for k in ("far","band"))
        refs.append(bank)
        stats.extend(test(grid,p,bank) for _,p in b.groupby("T"))
    out = pd.DataFrame(stats)
    out.to_csv("bt2_validation.csv",index=False,float_format="%.11g")
    pd.concat(refs).to_csv("bt2_rotation.csv",index=False,float_format="%.11g")
    for k in ("local","far","band"):
        variants = [out[k+v]<out["native"+v] for v in ("75","100","125")]
        print(k,len(out),variants[1].sum(),np.logical_and.reduce(variants).sum(),
              out.native100.median(),out[k+"100"].median())
