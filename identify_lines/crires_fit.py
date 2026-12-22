"""Register old CRIRES on the simultaneous terrestrial and stellar controls."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from crires_seed import C,DX,E,GOOD,X,off

T = X/511.5-1.
POLY = np.polynomial.polynomial.polyvander(T,3)
BLAZE = np.column_stack([np.polynomial.legendre.legvander(T,4),(-1.)**X])


def grid(d,x):
    u = d["grid"]
    use = (u>x[0]-70.)&(u<x[-1]+70.)
    return u[use],d["tau"][:,use]


def calibrate(spec,r,sky,star,start):
    w,f,e,_ = spec
    x = C*np.log(w)
    scale = np.nanpercentile(f,80)
    y,unc = f/scale,np.hypot(.019,e/scale)
    u,z = grid(sky,x)
    h,s = star["grid"],star["flux"]
    wave = x+POLY@start
    use = np.isfinite(y+unc)&(y>0)&(y<1.9)&(unc<.25)&off(wave,r,130.)
    assert use.sum()>215
    y,unc = y[use],unc[use]
    design = BLAZE[use]
    def predict(p):
        transmission = np.exp(-np.exp(p[:4])@z)
        source = 1+p[10]*(np.interp(u+r.bvc-18.-p[9],h,s)-1.)
        flux = gaussian_filter1d(source*transmission,np.exp(p[4])/(2.35482*DX))
        return np.exp(design@p[11:])*np.interp(x[use]+POLY[use]@p[5:9],u,flux)
    p = np.r_[np.zeros(4),np.log(3.3),start,0.,1.,np.zeros(design.shape[1])]
    p[11:] = np.linalg.lstsq(design,np.log(y.clip(.18)/predict(p).clip(.18)),rcond=None)[0]
    prior = np.r_[np.zeros(4),np.log(3.3),start,0.,1.,np.zeros(design.shape[1])]
    sig = np.r_[1.8,.4,.4,.5,.24,4.,4.,3.,1.5,4.,.35,1.,.6,.5,.4,.3,.1]
    def residual(a):
        return np.r_[(predict(a)-y)/unc,(a-prior)/sig]
    bounds = np.r_[4.,1.5,1.5,1.5,.53,12.,11.,9.,5.,10.,.85,np.full(5,2.),.27]
    fit = least_squares(residual,p.clip(prior-bounds,prior+bounds),
                        bounds=(prior-bounds,prior+bounds),loss="soft_l1",max_nfev=48)
    p = fit.x
    err = np.linalg.pinv(fit.jac.T@fit.jac)
    se = np.sqrt(np.abs(np.diag(err)))
    return dict(n=use.sum(),cost=fit.cost/len(y),mad=np.median(abs(predict(p)-y)),
                shift=p[5],slope=p[6],curve=p[7],cubic=p[8],rv=18.+p[9],rv_err=se[9],
                wave_err=se[5],contrast=p[10],odd=p[-1],R=C/np.exp(p[4]),R_error=se[4],
                water=np.exp(p[0]),ch4=np.exp(p[1]),dry=np.exp(p[3]),bounds=abs(fit.active_mask).sum(),
                success=fit.success)


if __name__=="__main__":
    name,source,*ids = sys.argv[1:]
    records = pd.read_csv(E/(source+".csv")).query(GOOD)
    if ids:
        records = records[records.pair.isin(list(map(int,ids)))]
    data = np.load(f"data/{source}.npz")
    seeds = pd.read_csv(E/"classicSeed.csv").query("mode=='both' and block==0")
    initial = seeds.groupby(["setup","chip"]).dx.median()
    sky = dict(np.load("data/classicSky.npz"))
    stars = {c:dict(np.load(f"data/condRZ_{c}.npz")) for c in "AB"}
    rows = []
    for pair,part in records.groupby("pair"):
        for r in part.itertuples():
            start = np.array([initial.at[(r.setup,r.chip)]+1.,-3.,-8.,0.])
            for c,s in stars.items():
                a = calibrate(data[r.key],r,sky,s,start)
                rows.append(dict(key=r.key,visit=r.visit,pair=r.pair,chip=r.chip,
                                 setup=r.setup,nod=r.nod,trace=r.trace,candidate=c,**a))
        print(pair,len(rows),flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(name+".csv",index=False,float_format="%.10g")
    z = d.pivot(index=["key","chip","trace"],columns="candidate",values="cost")
    print((z.B/z.A).groupby(level=["trace","chip"]).agg(["min","median","max"]))
