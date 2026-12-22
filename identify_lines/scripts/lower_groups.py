"""Count repeated lower levels near K-band features and compare translated windows."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import C,partition,strengths
from hotparts import DIR,LISTS

E = Path("mceg/evidence")
FLOOR = 1.e-23
LIMIT = 20.


def select(gas):
    pf = partition(str(DIR/LISTS[gas]))
    for b in range(42,47):
        z = np.load(f"data/{gas}_{b}.npz")
        a,g,nu,el = (z[k] for k in ("A","g","nu","el"))
        s = strengths(1300.,a,g,nu,el,pf)
        use = s>=FLOOR
        frame = pd.DataFrame({k:x[use] for k,x in zip(["A","g","nu","el"],[a,g,nu,el])})
        for k in ("l","u","jl","ju","unc"):
            frame[k] = z[k][use]
        print(gas,b,len(frame),flush=True)
        yield frame.assign(s=s[use])


def shifts(sites):
    yield "observed",np.zeros((1,len(sites)))
    dv = np.r_[np.arange(-1450.,-119.,2.),np.arange(120.,1451.,2.)]
    yield "common",np.broadcast_to(dv[:,None],(len(dv),len(sites)))
    rng = np.random.default_rng(703)
    order = sites.order.to_numpy()
    yield "by_order",rng.choice(dv,(5000,order.max()+1))[:,order]


def counts(lines,sites):
    x = C*np.log(1.e4/lines.nu.to_numpy())
    y = C*np.log(sites.target.to_numpy())
    lo_band,hi_band = C*np.log(1.e4/np.array([4700.,4200.]))
    assert np.all(np.diff(x)>=0)
    _,idx = np.unique(lines.l,return_inverse=True)
    for scheme,array in shifts(sites):
        assert y.min()+array.min()-LIMIT>lo_band and y.max()+array.max()+LIMIT<hi_band
        lo = np.searchsorted(x,y+array-LIMIT)
        hi = np.searchsorted(x,y+array+LIMIT)
        for k,(a,b) in enumerate(zip(lo,hi)):
            ids = np.concatenate([np.unique(idx[i:j]) for i,j in zip(a,b)])
            n = np.bincount(ids)
            yield dict(control=scheme,index=k,maximum=n.max(initial=0),
                       two=(n>=2).sum(),three=(n>=3).sum(),four=(n>=4).sum())


if __name__=="__main__":
    gas = sys.argv[1]
    sites = pd.read_csv(E/"open.csv").query("order<=83")
    d = pd.concat(select(gas)).sort_values("nu",ascending=False).reset_index(drop=True)
    assert not d.duplicated(["u","l"]).any()
    tests = []
    for floor in (FLOOR,5.e-23):
        for unc in (.01,100.):
            use = d[(d.unc<=unc)&(d.s>=floor)]
            tests.append(pd.DataFrame(counts(use,sites)).assign(floor=floor,unc=unc))
    null = pd.concat(tests)
    rows = []
    for (floor,unc),g in null.groupby(["floor","unc"]):
        ref = g.iloc[0]
        for key,ctrl in g[g.control!="observed"].groupby("control"):
            for stat in ("maximum","two","three","four"):
                r = ctrl[stat]
                rows.append(dict(gas=gas,floor=floor,unc=unc,scheme=key,metric=stat,
                                 observed=ref[stat],n=len(ctrl),median=r.median(),
                                 fraction=(r>=ref[stat]).mean()))
    pd.DataFrame(rows).to_csv(gas+"_lower_counts.csv",index=False,float_format="%.10g")
    v = C*np.log(1.e4/d.nu.to_numpy()[:,None]/sites.target.to_numpy())
    k = abs(v).argmin(axis=1)
    d["target"] = sites.target.to_numpy()[k]
    d["v"] = v[np.arange(len(d)),k]
    hits = d[abs(d.v)<=LIMIT]
    n = hits.groupby("l").target.nunique()
    d["regions"] = d.l.map(n).fillna(0).astype(int)
    selected = d[(d.regions>=3)|((gas=="CH4")&d.l.isin([733933,1145804]))]
    selected.to_csv(gas+"_lower_lines.csv",index=False,float_format="%.12g")
    print(len(sites),len(d),len(selected),flush=True)
