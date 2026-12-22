"""Check identifiability of a stellar core and a foreground on the native spectra."""

import numpy as np
import pandas as pd

from frames import CHECKS, OVERLAP
from profiles import fwhm


def curve(v,w):
    nodes = np.arange(-100.,101.,5.)
    a = np.exp(-.5*((v[...,None]-nodes)/w)**2)
    return a/np.linalg.norm(a,axis=-1,keepdims=True)


def trial(data,c,m,t,equal):
    day,bvc = data["day"],data["bvc"]
    v,x,y,pixel = [data[f"{c}{m}_{t}_{k}"] for k in ("v","earth","residual","pixel")]
    # Both coordinates pass through zero at the center of the mean exposure.
    x = x+bvc.mean()
    keep = np.isfinite(y)&(abs(v)<=65.)&(abs(y)<.4)
    if t==2.25475:
        keep &= (pixel<1169)|(pixel>1178)
    keep[keep.sum(axis=1)<16] = False
    core = keep&(abs(v)<=6)
    sigma = fwhm(t)/2.35482
    w = (8. if c=="A" else 12.)
    s = curve(v,6. if equal else w)
    g = curve(x,6. if equal else sigma)
    # Each injection goes through the actual masks, sampling and velocity drift.
    signals = np.stack([y,.05*np.exp(-.5*(v/w)**2),.05*np.exp(-.5*(x/sigma)**2)],axis=-1)
    # Remove a common offset from data and all modes within each exposure.
    def center(a):
        z = np.where(keep[...,None],a,0.)
        mean = z.sum(axis=1)/keep.sum(axis=1).clip(1)[:,None]
        return np.where(keep[...,None],z-mean[:,None,:],0.)
    a,b = center(np.concatenate([s,g],axis=-1)),center(signals)
    nights = sorted(np.unique(day),key=lambda n:bvc[day==n].mean())
    night = np.array([nights.index(n) for n in day])
    norm = np.array([(day==n).sum() for n in day])
    weight = (1./norm)[:,None]*keep
    gram = np.einsum("ij,ijk,ijl->ikl",weight,a,a,optimize=True)
    rhs = np.einsum("ij,ijk,ijl->ikl",weight,a,b,optimize=True)
    n = s.shape[2]
    rows,profiles = [],[]
    def energy(r,use):
        return np.average(r[use]**2,weights=weight[use])
    def mean(z,mask):
        if not mask.any():
            return np.full(z.shape[-1],np.nan)
        return np.average(z[mask],axis=0,weights=weight[mask])
    for k,split in enumerate([[],*np.array_split(np.arange(len(nights)),5)]):
        held = np.isin(night,split)
        train = ~held
        evaluate = held if k else train
        area = evaluate[:,None]&keep&(abs(v)<35.)
        if not area.any():
            continue
        gram0 = gram[train].sum(axis=0)
        rhs0 = rhs[train].sum(axis=0)
        # Equal 0.05 priors and 0.05 effective noise per native sample per night.
        regular = gram0+np.eye(2*n)
        modes = np.linalg.solve(regular,rhs0)
        star = a[:,:,:n]@modes[:n]
        earth = a[:,:,n:]@modes[n:]
        single_s = a[:,:,:n]@np.linalg.solve(regular[:n,:n],rhs0[:n])
        single_g = a[:,:,n:]@np.linalg.solve(regular[n:,n:],rhs0[n:])
        row = dict(component=c,order=m,target=t,equal=equal,fold=k,nights=len(np.unique(day[evaluate])),
                   centers=len(np.unique(day[core.any(axis=1)])),central=core.sum())
        for name,z in zip(("observed","stellar","ground"),(b,star,earth)):
            # Always report the fitted core on the same sampling, including held-out folds.
            row[name],row[name+"_s"],row[name+"_g"] = mean(z,core)
        for name,z in zip(("zero","star","earth","joint"),(b*0.,single_s,single_g,star+earth)):
            row[name+"_mse"] = energy((b-z)[:,:,0],area)
        rows.append(row)
        if k==0:
            for j in np.arange(-60,61,2):
                use = keep&(abs(v-j)<1.)
                if use.any():
                    profiles.append(dict(component=c,order=m,target=t,equal=equal,v=j,pixels=use.sum(),
                              observed=mean(b,use)[0],stellar=mean(star,use)[0],ground=mean(earth,use)[0]))
    return rows,profiles


if __name__=="__main__":
    targets = pd.read_csv("mceg/evidence/open.csv")
    pairs = list(zip(targets.order,targets.target))+OVERLAP+CHECKS
    data = np.load("data/native.npz")
    rows,profiles = [],[]
    for m,t in pairs:
        for c in "AB":
            for equal in (False,True):
                fits,z = trial(data,c,m,t,equal)
                rows.extend(fits)
                profiles.extend(z)
    pd.DataFrame(rows).to_csv("split_frames.csv",index=False,float_format="%.9g")
    pd.DataFrame(profiles).to_csv("split_profiles.csv",index=False,float_format="%.9g")
