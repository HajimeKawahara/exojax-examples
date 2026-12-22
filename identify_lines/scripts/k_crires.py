"""Predict the K-band profiles on the native CRIRES detectors."""

import sys

import numpy as np
import pandas as pd

from k_heads import C,SITES,calibrate,orthramp,whitening

DET = {76:4,77:3,78:1}


def bank(prefix,c):
    if prefix.startswith("cond"):
        d = dict(np.load(f"data/{prefix}_{c}.npz"))
        grid,f = d.pop("grid"),d.pop("flux")
        return grid,dict(flux=f,**{k:f+y for k,y in d.items() if not k.startswith("blend_")})
    # Adjacent orders use the same atmosphere. Join their arbitrary scales
    # inside the overlap, >100 km/s away from the selected sites.
    b = dict(np.load(f"data/{prefix}78_{c}.npz"))
    x = b.pop("grid")
    for m in (77,76):
        d = dict(np.load(f"data/{prefix}{m}_{c}.npz"))
        u = d.pop("grid")
        seam = .5*(u[0]+x[-1])
        mask = abs(x-seam)<20.
        assert mask.sum()>10
        ratio = np.median(b["disk"][mask]/np.interp(x[mask],u,d["disk"]))
        for k in b:
            b[k] = np.r_[b[k][x<seam],ratio*d[k][u>=seam]]
        x = np.r_[x[x<seam],u[u>=seam]]
    # Use one uniform velocity grid for the instrumental convolution.
    grid = np.arange(x[0],x[-1],.5)
    return grid,{k:np.interp(grid,x,y) for k,y in b.items()}


def run(c,m,model,centers,R,reference="disk"):
    filename = "luhman16a_spectra_detector1" if c=="A" else "luhman16b_spectra"
    data = np.loadtxt("data/"+filename+".csv",skiprows=1,delimiter=",")
    w,y,e = np.split(data,np.flatnonzero(np.diff(data[:,0])>.001)+1)[DET[m]-1].T
    x = C*np.log(w)-(28. if c=="A" else 25.5)
    keep = np.isfinite(y+e)&(e>0)
    if c=="B":
        lam,flux,_ = np.loadtxt("data/luh16B_spectrum_model.dat",unpack=True)
        keep &= np.isin((w*1.e7).round(),(lam*1.e3).round())
        np.testing.assert_allclose(y[keep],np.interp(w[keep],lam*1.e-4,flux),atol=1.e-7)
    train = keep.copy()
    for t in centers:
        train &= abs(x-C*np.log(t))>110.
    grid,library = model
    assert train.sum()>275 and x[0]>grid[0]+30 and x[-1]<grid[-1]-30
    sigma = np.hypot(e,.012)
    key = dict(component=c,order=m,detector=DET[m],R=R)
    fits,scores,samples = [],[],[]
    f = {}
    for label,flux in library.items():
        pred,info = calibrate(x,y,sigma,train,grid,flux,C/R,True)
        f[label] = pred
        fits.append(dict(**key,variant=label,n=train.sum(),rms=np.std((y-pred)[train]),**info))
    base = f[reference]
    white,_ = whitening(y-base,sigma,train)
    changes = np.column_stack([g-base for g in f.values()])
    for target in SITES[m]:
        v = x-C*np.log(target)-fits[0]["rv"]
        ii = keep&(abs(v)<=50)
        if ii.sum()<15:
            continue
        core = ii&(abs(v)<=6)
        row = dict(**key,target=target)
        samples.append(pd.DataFrame(dict(**row,v=v[ii],y=y[ii],error=e[ii],**{k:g[ii] for k,g in f.items()})))
        wht = white(ii)
        r,g = wht(y-base),wht(changes)
        j = wht(np.column_stack([base,base*v/50.,np.gradient(base,x)]))
        z = orthramp(r,j,g,np.ones(len(r)))
        h,q = [np.asarray(z[k]) for k in ("score","q")]
        scores.append(pd.DataFrame(dict(**row,variant=list(f),pixels=ii.sum(),central=core.sum(),
                      disk=np.mean((y-base)[core]),delta=changes[core].mean(axis=0),
                      fixed=2*r@g-(g*g).sum(0),projected=2*h-q,q=q)))
    return pd.DataFrame(fits),pd.concat(scores),pd.concat(samples)


if __name__=="__main__":
    name,prefix,*base = sys.argv[1:]
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,
                              np.concatenate(list(SITES.values()))])
    results = []
    for c in "AB":
        model = bank(prefix,c)
        for m in ([78] if c=="A" else DET):
            for R in (100000,80000,120000):
                results.append(run(c,m,model,centers,R,*base))
            print(c,m,flush=True)
    for k,rows in zip(("fits","scores","samples"),zip(*results)):
        pd.concat(rows).to_csv(name+"_"+k+".csv",index=False,float_format="%.11g")
