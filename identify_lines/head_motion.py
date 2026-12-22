"""Predict the blue CO bandhead lobe with or without an explicit spin dependence."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from shared_profiles import C,DV,E,STEP,kernel,measure
from thermal_sequence import data,model

BLUE = {76:2.352295,77:2.32248,78:2.29338}


def selected(m,target):
    d = pd.read_csv(E/"thermal_selected.csv").query("order==@m and group=='L'")
    sample = {a[0]:a for a in data(m,"seqCO")}
    for temp,z in d.drop_duplicates("name").groupby("temp"):
        o,fixed,gases,edits = model(m,temp)
        grid = C*np.log(1.e4/o.grid[::-1])
        for r in z.itertuples():
            _,x,y,good,spin,width,_ = sample[r.name]
            use = good&(y>0)&np.isfinite(y)&(x>grid[0]+105.)&(x<grid[-1]-105.)
            v = x[use]-C*np.log(target)
            control = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
            train = (abs(x[use,None]-C*np.log(control))>100.).all(axis=1)
            assert train.sum()==r.controls
            k = gaussian_filter1d(kernel(float(spin)),width/STEP/2.35482)
            def flux(tau):
                f = np.log(np.convolve(o.emit(np.maximum(tau,0.))[::-1],k,"same"))
                return r.contrast*np.interp(x[use]-r.rv,grid,f)
            tau = fixed+o.bg["cloud"]/r.pc**2
            partial = {g:getattr(r,"scale_"+g)*a for g,a in gases.items()}
            tau = tau+sum(partial.values())
            base = flux(tau)
            delta = np.log(y[use])-base
            poly = np.polynomial.legendre.legvander(2*(v-v.mean())/np.ptp(v),4)
            resid = delta-poly@(np.linalg.pinv(poly[train])@delta[train])
            np.testing.assert_allclose(max(.008,1.4826*np.median(abs(resid[train]))),r.noise,atol=1.e-7)
            omit = {"no_"+g:flux(tau-partial[g])-base for g in ("ch4","h2s","nh3")}
            out = pd.DataFrame(dict(name=r.name,order=m,target=target,method="selected",v=v,
                                    spin=spin,R=C/width,base=1.+base-np.median(base),
                                    contrast=1.,tr=1.,error=0.,mad=r.noise/1.4826,
                                    no_feh=0.,no_minor=0.,residual=resid,**omit))
            yield out[abs(v)<70.]


def profiles(m):
    target = BLUE[m]
    d = pd.read_csv(E/"seqCO_profiles.csv").query("order==@m and target==@target")
    fits = pd.read_csv(E/"seqCO_fits.csv")
    cols = ["order","name","method"]
    z = d.merge(fits[cols+["spin","R","contrast","mad"]],on=cols,validate="m:1")
    for _,a in z.groupby(["method","name"]):
        yield a.assign(no_feh=0.)
    yield from selected(m,target)


def compare(m):
    head = pd.read_csv(E/"bandheads.csv").query("order==@m")["head"].unique().item()
    dv = DV+C*np.log(BLUE[m]*head/1.e4)
    # Use the same stars when evaluating the two held-out positions.
    common = -np.arange(51.)
    factor = -np.linspace(0.,1.15,51)
    assert dv[0]<common[-1] and dv[-1]>0.
    rows = []
    for z in profiles(m):
        if len(z)<20:
            continue
        r = z.iloc[0]
        response = next(measure(z,.85),None)
        if response is None:
            continue
        _,h,q = response
        # A fixed width floor represents an unresolved intrinsic profile.
        scaled = factor*np.hypot(r.spin,5.)
        assert scaled.min()>=common.min()
        s = np.divide(h,np.sqrt(q),out=np.zeros_like(h),where=q>0.)
        s = 5.*np.tanh(s/5.)
        def at(v):
            ok = np.interp(v,dv,(q>0.).astype(float))>.99999
            return np.where(ok,np.interp(v,dv,s),np.nan)
        rows.append(dict(name=r["name"],spin=r.spin,method=r.method,
                         fixed=at(common),scaled=at(scaled)))
    for method,z in pd.DataFrame(rows).groupby("method"):
        n = len(z)
        assert z.name.is_unique
        a,b = np.stack(z.fixed),np.stack(z.scaled)
        for i,r in enumerate(z.itertuples()):
            def select(score):
                ref = np.delete(score,i,axis=0)
                count = np.isfinite(ref).sum(axis=0)
                stat = np.nansum(ref,axis=0)/np.sqrt(count.clip(1))
                j = np.where(count>=5,stat,-np.inf).argmax()
                return j,count[j]
            j,nf = select(a)
            k,ns = select(b)
            both = nf>=5 and ns>=5 and np.isfinite(a[i,j]+b[i,k])
            own = np.nanargmax(a[i]) if np.isfinite(a[i]).any() else None
            yield dict(order=m,method=method,name=r.name,spin=r.spin,n=n,
                       full=np.isfinite(a[i]).all(),paired=both,fixed_train=nf,scaled_train=ns,
                       fixed_v=common[j] if nf>=5 else np.nan,factor=factor[k] if ns>=5 else np.nan,
                       scaled_v=factor[k]*np.hypot(r.spin,5.) if ns>=5 else np.nan,
                       fixed=a[i,j] if both else np.nan,scaled=b[i,k] if both else np.nan,
                       difference=b[i,k]-a[i,j] if both else np.nan,
                       individual_v=common[own] if own is not None else np.nan,
                       maximum=a[i,own] if own is not None else np.nan)


if __name__=="__main__":
    tag,m = sys.argv[1:]
    out = pd.DataFrame(compare(int(m)))
    assert out.method.nunique()==3
    out.to_csv(tag+".csv",index=False,float_format="%.9g")
