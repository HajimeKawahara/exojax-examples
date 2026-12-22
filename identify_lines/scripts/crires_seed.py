"""Estimate the old CRIRES dispersion errors from off-target lines."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from rr_science import C,DX,E,atmosphere

X = np.arange(1024)
SITES = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,2.303749])
GOOD = "sn>=8 and bins>=3 and leak<.1 and error<.08 and 9<separation<19"


def sky_grid(group):
    return atmosphere(C*np.log(group.start.min())-155.,C*np.log(group.end.max())+155.)


def off(x,r,radius=170.):
    v = x+r.bvc-18.
    mask = (X>=12)&(X<=1010)
    for t in SITES:
        mask &= abs(v-C*np.log(t))>radius
    return mask


def coarse(spec,sky,stars,r):
    w,f,e,_ = spec
    x = C*np.log(w)
    u,z = sky
    source = np.mean([np.interp(u+r.bvc-18.,s["grid"],s["flux"]) for s in stars],axis=0)
    atm = np.exp(-z.sum(0))
    du = np.arange(-90.,90.1,1.)
    def high(y,sigma):
        return y-gaussian_filter1d(y,sigma)
    scale = np.nanmedian(f)
    ok = off(x,r)&np.isfinite(f+e)&(f>0.)&(f<1.7*scale)
    y = np.interp(X,X[ok],f[ok]/scale)
    a = high(y,8.).clip(-.6,.45)
    for mode,template in [("sky",atm),("both",atm*source)]:
        ref = high(gaussian_filter1d(template,1.5/DX),14./DX)
        g = np.interp(x+du[:,None],u,ref)
        for j,segment in enumerate([X,*np.array_split(X,7)]):
            pixels = segment[ok[segment]]
            if len(pixels)<55:
                continue
            b,v = g[:,pixels],a[pixels]
            cor = (b@v)/np.maximum(np.linalg.norm(b,axis=1)*np.linalg.norm(v),1.e-10)
            k = np.argmax(cor)
            yield dict(key=r.key,setup=r.setup,chip=r.chip,nod=r.nod,trace=r.trace,
                       pair=r.pair,mode=mode,block=j,dx=du[k],pixel=pixels.mean(),n=len(v),
                       corr=cor[k],next=max(cor[abs(du-du[k])>8]))


if __name__=="__main__":
    name,parent = sys.argv[1:]
    d = pd.read_csv(E/(parent+".csv")).query(GOOD)
    store = np.load(f"data/{parent}.npz")
    stars = [dict(np.load(f"data/condRZ_{c}.npz")) for c in "AB"]
    rows = []
    for key,group in d.groupby(["setup","chip"]):
        sky = sky_grid(group)
        for r in group.itertuples():
            rows.extend(coarse(store[r.key],sky,stars,r))
        print(key,len(group),flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(name+".csv",index=False,float_format="%.9g")
    print(df.query("mode=='both' and block==0").groupby(["setup","chip"])[["dx","corr"]].median())
