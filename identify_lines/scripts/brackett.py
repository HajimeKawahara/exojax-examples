"""Transfer broad residuals between Brackett lines in the observer frame."""

from zipfile import ZipFile
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from check_atlas import C,read_order
from epochs import exposures
from frames import native

ORDERS = {7:82,8:92,10:103,11:107,12:109,13:111,14:113,15:114,16:115,17:116,18:117,19:118,20:118}
TEST = {7:2.16681,8:1.94519,10:1.73535,19:1.52595,20:1.51877}
GRID = np.arange(-360.,361.,4.)


def profiles(archive,centers,lines):
    observed,clean,velocity = {},{},{}
    for n,m in ORDERS.items():
        spec,bvc,day = exposures(archive,m)
        x = spec[:,:,0]
        v = C*np.log(x/lines[n])-C*np.log1p(bvc[:,None]/C)
        for c in "AB":
            rv,_,_,y = native(spec,c,m,centers)
            w,_,_,model,good,*_ = read_order(c,m)
            f = np.interp(x,w,model)
            valid = (np.interp(x,w,good.astype(float))==1)&(f>.3)&(abs(y)<.3)
            z = np.where(valid,y/f,np.nan)
            def project(d):
                a = np.array([np.interp(GRID,u,r,left=np.nan,right=np.nan) for u,r in zip(v,d)])
                return np.array([np.nanmean(a[day==j],axis=0) for j in np.unique(day)])
            observed[n,c] = project(z)
            for t in centers:
                z[abs(C*np.log(x/t)-rv)<70.] = np.nan
            clean[n,c] = project(z)
            if n in TEST:
                p = C*np.log(TEST[n]/lines[n])+rv-C*np.log1p(bvc/C)
                velocity[n,c] = np.array([p[day==j].mean() for j in np.unique(day)])
    return observed,clean,velocity


def blur(y,k):
    s = np.isfinite(y)
    h = gaussian_filter1d(s.astype(float),k/4.,axis=-1)
    g = gaussian_filter1d(np.where(s,y,0.),k/4.,axis=-1)
    return np.where(h>.35,g/h.clip(.01),np.nan)


def compare(y,pred,v):
    ok = np.isfinite(y+pred)
    if v is None:
        v = np.zeros(len(y))
    x = GRID[None,:]-v[:,None]
    train = ok&(abs(x)>70.)&(abs(GRID)<300.)
    valid = ok&(abs(x)<=50.)
    core = ok&(abs(x)<=8.)
    # Fit only a single scale from outside the central 140 km/s.
    g,r = pred[train],y[train]
    if len(g)<40 or valid.sum()<40:
        return {}
    scale = np.clip(g@r/(g@g),0.,4.)
    def gain(q,r,g):
        return 1.-np.nansum((r[q]-g[q])**2)/np.nansum(r[q]**2)
    def moving(a):
        z = np.where(ok,a,np.nan)
        z -= np.nanmean(z,axis=0)
        return z-np.nanmean(z,axis=1,keepdims=True)
    def center(a):
        return np.nanmedian(np.nanmedian(np.where(core,a,np.nan),axis=1))
    return dict(train=train.sum(),valid=valid.sum(),center=core.sum(),v=np.mean(v),scale=scale,
                y=center(y),prediction=center(pred),adjusted=scale*center(pred),
                transfer=gain(valid,y,pred),scaled=gain(valid,y,scale*pred),
                whole=gain(ok,y,pred),variable=gain(valid,moving(y),moving(pred)),
                broad=gain(ok,moving(y),moving(pred)))


def run():
    d = np.load("data/atomNIST.npz")
    positions = 1.e4/d["nu"][(d["species"]=="H_I")&np.isclose(d["el"],102823.904,rtol=0.,atol=.001)]
    lines = dict(enumerate(np.sort(positions)[::-1],7))
    centers = pd.read_csv("table4.csv").rest_um
    with ZipFile("data/each_epoch_spectra.zip") as f:
        obs,clean,velocity = profiles(f,centers,lines)
    rows,samples = [],[]
    for n,m in ORDERS.items():
        for c,other in zip("AB","BA"):
            for width in (12.,35.):
                refs = np.stack([blur(clean[j,other],width) for j in ORDERS if j>=10 and j!=n])
                p = np.nanmedian(refs,axis=0)
                p[np.isfinite(refs).sum(axis=0)<4] = np.nan
                y = obs[n,c]
                for source,g in [("other_lines",p),("same_line",blur(obs[n,other],width))]:
                    key = dict(component=c,n=n,order=m,rest=lines[n],target=TEST.get(n),width=width,source=source)
                    row = compare(y,g,velocity.get((n,c)))
                    rows.append(dict(**key,**row))
                    if width==12.:
                        samples.append(pd.DataFrame(dict(**key,v=GRID,observed=np.nanmedian(y,axis=0),
                            predicted=np.nanmedian(g,axis=0),nights=np.isfinite(y).sum(axis=0))))
        print(n,m,flush=True)
    pd.DataFrame(rows).to_csv("brackett.csv",index=False,float_format="%.10g")
    pd.concat(samples).to_csv("brackett_profiles.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        run()
