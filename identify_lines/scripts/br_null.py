"""Repeat the Br gamma substitution at other positions in the same order."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from br_pair import LO,HI,T
from epochs import C,exposures
from frames import native,read_order
from profiles import convolve_rigid_rotation,fwhm

E = "mceg/evidence/"


def kernel(c,v):
    x = np.linspace(-100.,100.,801)
    ip = np.exp(-4.*np.log(2.)*(x/fwhm(T))**2)
    rot = np.asarray(convolve_rigid_rotation(ip,x,13.9 if c=="A" else 24.9))
    return np.interp(v,x,rot/rot.max())


def average(r,e,idx,weight):
    y = r[idx]
    a = np.ones_like(y)
    if isinstance(weight,np.ndarray):
        a *= weight[:,None]
    elif weight=="variance":
        a = 1./np.square(e[idx])
    a = np.where(np.isfinite(y+a),a,0.)
    return np.sum(a*np.nan_to_num(y),axis=0)/np.where(a.sum(0)>0.,a.sum(0),np.nan)


def analyze(c,raw,group,weights):
    w,f,err,m,good,_,rv = read_order(c,82)
    centers = pd.read_csv("table4.csv").rest_um.values
    _,_,e,a = native(raw,c,82,centers)
    def sample(y):
        return np.array([np.interp(w,x,z,left=np.nan,right=np.nan) for x,z in zip(raw[:,:,0],y)])
    r,s = sample(a),sample(e)
    ids = group.index[~group.flagged].to_numpy()
    pairs = [group.loc[ids].index[group.loc[ids].standard==star].to_numpy()
             for star in group.loc[ids].standard.unique()]
    assert len(ids)==8 and len(pairs)==4 and all(len(p)==2 for p in pairs)
    fitted = weights.query("component==@c and method=='fitted' and guard==35").iloc[0]
    fitted = np.fromstring(fitted.weights,sep=" ")
    assert len(fitted)==8 and fitted.min()>=0.
    v = C*np.log(w/T)-C*np.log1p(rv/C)
    sigma = np.std((f-m)[good])
    chosen = dict(mean=average(r,s,ids,"mean"),variance=average(r,s,ids,"variance"),
                  fitted=average(r,s,ids,fitted))
    for j,pair in enumerate(pairs):
        chosen[f"drop_{j}"] = average(r,s,np.setdiff1d(ids,pair),"mean")
    all_obs = average(r,s,np.arange(len(r)),"mean")
    # Keep the red boundary at its published offset from the site.
    valid = good&(np.isfinite(r[ids]).sum(0)==len(ids))&np.isfinite(all_obs)
    cut = (C*np.log(LO/T)-C*np.log1p(rv/C),C*np.log(HI/T)-C*np.log1p(rv/C))
    eligible = valid&(v>v[0]+160.)&(v<v[-1]-160.)&((v<-360.)|(v>155.))
    for t in centers:
        eligible &= abs(v-C*np.log(t/T))>110.
    grid = np.linspace(-55.,55.,221)
    response = kernel(c,grid)
    target = np.argmin(abs(v))
    for j in np.r_[target,np.flatnonzero(eligible)]:
        d = v if j==target else v-v[j]
        select = valid&(abs(d)<=50.)
        u = d[select]
        core = abs(u)<=6.
        if core.sum()<4 or len(u)<40 or u.min()>-40. or u.max()<40.:
            assert j!=target
            continue
        # A fixed, equal-weight test of the local profile after slope removal.
        x = np.column_stack([np.ones_like(u),u])
        h = np.interp(u,grid,response)
        h -= x@np.linalg.lstsq(x,h,rcond=None)[0]
        h /= h@h
        part = (u>=cut[0])&(u<=cut[1])
        def stats(k,y):
            # Do not join runs across missing pixels.
            above = np.zeros(len(w),bool)
            above[select] = y>3.*sigma
            ran = np.diff(np.flatnonzero(np.diff(np.r_[0,above,0])).reshape(-1,2),axis=1)
            return dict(component=c,index=j,offset=v[j],site=j==target,method=k,
                        n=len(u),core=y[core].mean(),peak=y@h,run=ran.max(initial=0),
                        threshold=3.*sigma,boundary=cut[1],error=err[select][core].mean())
        yield stats("published",(f-m)[select])
        yield stats("all",all_obs[select])
        for key,y in chosen.items():
            if key.startswith("drop_") and j!=target:
                continue
            patch = np.where(part,y[select],all_obs[select])
            yield stats(key,patch)
            if not key.startswith("drop_"):
                yield stats("delta_"+key,patch-all_obs[select])


if __name__=="__main__":
    groups = pd.read_csv(E+"a1_groups.csv")
    weights = pd.read_csv(E+"br_weights.csv")
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        spec,_,_ = exposures(archive,82)
    d = pd.DataFrame(row for c in "AB" for row in analyze(c,spec,groups,weights))
    assert np.isfinite(d[["peak","core"]]).all().all()
    rows = []
    for (c,key),s in d.groupby(["component","method"]):
        trial, = s[s.site].itertuples(index=False)
        off = s[~s.site]
        z = dict(trial._asdict(),controls=len(off))
        for k in ("peak","core"):
            if len(off):
                z[k+"_rank"] = np.mean(abs(off[k])<=abs(z[k]))
        rows.append(z)
    pd.DataFrame(rows).to_csv("br_null.csv",index=False,float_format="%.9g")
    d.to_csv("br_windows.csv",index=False,float_format="%.9g")
