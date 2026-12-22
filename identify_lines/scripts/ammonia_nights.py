"""Test the NH3 six-line prediction per night with cross-component sky models."""

import numpy as np
import pandas as pd

from sky_split import MODES,derivatives,predict
from telluric import VMR,parameters

T = 2.18466
SHIFTS = np.arange(-24.,25.,1.)


def scores(c,m,d,frames,basis,oh,table):
    v,y,a,_,trans = predict(T,m,c,frames,basis,oh)
    err = frames[f"{c}{m}_{T}_err"]
    train = table[(table.order==m)&(table.component!=c)]
    np.testing.assert_allclose(train.bvc,frames["bvc"],atol=.00001)
    sky = np.einsum("ijkl,il->ij",a,train[MODES].values)
    slope = np.gradient(d.ref,d.v)
    j = np.stack([np.interp(v,d.v,g) for g in [d.ref,d.ref*d.v/50.,slope]],axis=-1)
    g = np.interp(v[:,:,None]-SHIFTS,d.v,d.site)
    valid = (abs(v)<=50)&np.isfinite(y+sky+err)&(abs(y)<.4)&(err>0)
    nights = np.unique(frames["day"])
    for cut in (.65,.85):
        for label,residual in [("raw",y),("sky",y-sky)]:
            for night in nights:
                h,q = [],[]
                for i in np.flatnonzero(frames["day"]==night):
                    ok = valid[i]&(trans[i]>=cut)
                    if ok.sum()<15 or np.ptp(v[i,ok])<55.:
                        continue
                    weight = 1./np.hypot(err[i,ok],.02)
                    design = j[i,ok]*weight[:,None]
                    fit = np.column_stack([residual[i,ok],g[i,ok]])*weight[:,None]
                    fit -= design@np.linalg.lstsq(design,fit,rcond=None)[0]
                    h.append(fit[:,0]@fit[:,1:])
                    q.append(np.sum(fit[:,1:]**2,axis=0))
                if h:
                    yield dict(component=c,order=m,cut=cut,method=label,night=night,
                               exposures=len(h),bvc=frames["bvc"][frames["day"]==night].mean(),
                               shift=SHIFTS,h=np.mean(h,axis=0),q=np.mean(q,axis=0))


if __name__=="__main__":
    inputs = np.load("data/native.npz")
    table = pd.read_csv("mceg/evidence/foreground_fit.csv")
    family = pd.read_csv("mceg/evidence/familyNH3_profiles.csv")
    oh = np.loadtxt("data/rousselot.dat")
    params = [parameters(s,np.load("data/hitran/standard_atmosphere.npz")) for s in VMR]
    basis = derivatives(T,params)
    rows = []
    for m in (81,82):
        for c in "AB":
            d = family.query("order==@m and component==@c")
            rows.extend(pd.DataFrame(r) for r in scores(c,m,d,inputs,basis,oh,table))
    result = pd.concat(rows,ignore_index=True)
    result.to_csv("nh3_nights.csv",index=False,float_format="%.10g")
    keys = ["component","order","cut","method"]
    # Resample entire nights in the same sequence for all matched comparisons.
    rng = np.random.default_rng(20261221)
    weights = rng.multinomial(29,np.full(29,1./29),size=4000)
    summary = []
    for group,d in result.groupby(keys):
        center = d[d["shift"]==0].sort_values("night")
        assert len(center)==29
        h,q = center.h.values,center.q.values
        amp = (weights@h)/(weights@q)
        scale = d.groupby("shift")[["h","q"]].sum()
        contrast = scale.h/np.sqrt(scale.q)
        summary.append(dict(**dict(zip(keys,group)),nights=len(h),exposures=center.exposures.sum(),
           positive=np.sum(h>0),better=np.sum(2*h>q),amplitude=h.sum()/q.sum(),
           lo=np.quantile(amp,.025),hi=np.quantile(amp,.975),best_shift=contrast.idxmax(),
           median=np.median(h/q),jack_min=np.min((h.sum()-h)/(q.sum()-q))))
    pd.DataFrame(summary).to_csv("nh3_repeat.csv",index=False,float_format="%.10g")
