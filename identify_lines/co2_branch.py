"""Predict terrestrial P(38)e with empirical profiles of neighboring CO2 lines."""

import warnings
from zipfile import ZipFile

import numpy as np
import pandas as pd

from epochs import exposures
from frames import native
from hitran_lines import DTYPE
from sky_split import compare
from telluric import C,read_order

M,T = 86,2.07405
J = np.arange(28,50,2)


def catalogue():
    d = np.fromfile("data/hitran/CO2.par",dtype=DTYPE)
    d = d[(d["iso"]==b"1")&(np.char.strip(d["globu"])==b"2 0 0 13")&
          (np.char.strip(d["globl"])==b"0 0 0 01")]
    sel = np.array([np.where(np.char.strip(d["locl"])==f"P {j}e".encode())[0].item() for j in J])
    return d[sel]["wav"].astype(float),d[sel]["int"].astype(float)


def sample(spec,bvc,c,centers,nu,target):
    _,_,_,r = native(spec,c,M,centers)
    rv = read_order(target,M)[-1]
    w,_,_,base,*_ = read_order(c,M)
    f = np.interp(spec[:,:,0],w,base)
    # Use the same stellar-frame grid at each CO2 line. The absolute
    # registration preserves that of the 2.07405 micron test in sky_split.
    grid = np.arange(-42.,43.,2.)
    t = T*nu[J==38]/nu
    vals = []
    for u in t:
        v = C*np.log(spec[:,:,0]/u)-C*np.log1p(rv/C)
        raw = np.where(abs(r)<.4,r,np.nan)
        y,q = [np.array([np.interp(grid,x,z,left=np.nan,right=np.nan)
                              for x,z in zip(v,a)]) for a in [raw,f]]
        vals.append(np.stack([y,q],axis=-1))
    obs,model = np.moveaxis(np.stack(vals,axis=1),-1,0)
    # A constant per line comes only from the two wings on that exposure.
    dr = obs/model.clip(.2)
    earth = grid[None,:]-C*np.log1p(bvc[:,None]/C)+C*np.log1p(rv/C)+C*np.log(T*nu[J==38]/1.e4)
    wings = abs(earth)>24.
    dr -= np.nanmedian(np.where(wings[:,None,:],dr,np.nan),axis=2,keepdims=True)
    return grid,obs,model,dr


def run():
    nu,s = catalogue()
    with ZipFile("data/each_epoch_spectra.zip") as a:
        spec,bvc,day = exposures(a,M)
    groups = [day==n for n in np.unique(day)]
    centers = pd.read_csv("table4.csv").rest_um
    rows,samples = [],[]
    for c in "AB":
        # Both components share the terrestrial wavelengths in each exposure.
        # Interpolate the other component using the target's velocity.
        inputs = {src:sample(spec,bvc,src,centers,nu,c) for src in "AB"}
        grid,y,f,_ = inputs[c]
        core = abs(grid)<=34
        for src in "AB":
            dr = inputs[src][-1]
            for j,line in enumerate(J):
                for size in (4,8):
                    idx = np.argsort(abs(J-line))[1:size+1]
                    for power in (0.,.5,1.):
                        g = dr[:,idx,:]*(s[j]/s[idx])[None,:,None]**power
                        p = np.nanmedian(g,axis=1)*f[:,j]
                        p[np.isfinite(g).sum(axis=1)<size//2] = np.nan
                        obs = np.where(np.isfinite(p),y[:,j],np.nan)
                        p[~np.isfinite(obs)] = np.nan
                        stats = compare(groups,grid[core],obs[:,core,None],p[:,core,None],["branch"])
                        if not stats:
                            continue
                        key = dict(component=c,source=src,j=line,nu=nu[j],neighbors=size,power=power)
                        rows.append(dict(**key,**stats))
                        if line==38 and power==.5 and size==8:
                            z = np.stack([obs,p,obs-p],axis=-1)
                            a = np.array([np.nanmean(z[group],axis=0) for group in groups])
                            med = np.nanmedian(a,axis=0)
                            samples.append(pd.DataFrame(dict(**key,v=grid,y=med[:,0],
                                         predicted=med[:,1],residual=med[:,2])))
    pd.DataFrame(rows).to_csv("co2_earth.csv",index=False,float_format="%.11g")
    pd.concat(samples).to_csv("co2_earth_profiles.csv",index=False,float_format="%.11g")


if __name__=="__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        run()
