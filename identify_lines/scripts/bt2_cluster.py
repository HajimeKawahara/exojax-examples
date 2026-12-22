"""Predict a held-out BT2 pressure plane using blended rotations in the other planes."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import wofz

from bt2_local import levels
from catalog import BASE,states
from opacity import line_parameters


def transitions():
    d = levels()
    z = states()
    lab = d[[10,11,12,3,13,14]].dropna().astype(int)
    pok = pd.DataFrame(z["labels"][1:],columns=lab.columns,index=np.arange(1,len(z["pok"])))
    def index(a):
        return a[~a.duplicated(keep=False)]
    pairs = index(lab).reset_index().merge(index(pok).reset_index(),on=list(lab.columns))
    i,j = pairs[0].values,pairs["index"].values
    ok = (abs(d.loc[i,1].values-z["pok"][j])<5.)&(d.loc[i,2].values==z["g"][j])
    match = np.zeros(len(d)+1,int)
    match[i[ok]] = j[ok]
    lines = pd.concat(pd.DataFrame(dict(np.load(f))) for f in sorted(Path("data").glob("btAll*.npz")))
    u,l = lines.u.values,lines.l.values
    upper,lower = d.loc[u],d.loc[l]
    return lines.assign(nu=upper[1].values-lower[1].values,el=lower[1].values,g=upper[2].values,
        ju=upper[3].values,jl=lower[3].values,ku=upper[13].fillna(-1).astype(int).values,
        kl=lower[13].fillna(-1).astype(int).values,pok_u=match[u],pok_l=match[l]).sort_values("nu")


def profile(x,p,nu,s,sig,gamma,ten=False):
    # Three nodes match the first five moments of ten equally spaced cells.
    shifts = np.arange(-4.5,5)*.001
    nodes,w = shifts,np.full(10,.1)
    if not ten:
        a = np.sqrt(sum(shifts**4)/sum(shifts**2))
        r = np.mean(shifts**2)/a**2
        nodes,w = np.array([-a,0.,a]),np.array([r/2,1-r,r/2])
    u = np.sqrt(2.)*sig
    z = (x[:,None,None]+nodes[:,None]-nu+1j*p*gamma)/u
    v = wofz(z)
    weight = w[:,None]*s/(u*np.sqrt(np.pi))
    f = (weight*v.real).sum(1)
    # Real part of i times the Faddeeva derivative.
    h = (weight*2*((v*z).imag-1./np.sqrt(np.pi))).sum(1)*p*gamma/u
    return f,h


def solve(x,y,p,d,t,site):
    nu,s,b,g = line_parameters(d,BASE,np.array([t]),np.ones(1))
    s,b,g = s[0],b[0],g[0]
    inside = abs(nu-1.e4/site)<1.75
    take = inside&(s>=max(1.e-24,.002*s[inside].max()))
    if not take.any():
        return [],{}
    # Use the thin plane for the remaining weak and unidentified lines.
    # An independent direct sum checks the catalogue and normalisation.
    thin = np.zeros(len(x))
    for j in range(0,len(d),128):
        k = slice(j,j+128)
        thin += profile(x,p[0],nu[k],s[k],b[k],g[k])[0].sum(1)
    core = abs(x-1.e4/site)<1.5
    obs = y[0,core]
    norm = (obs@thin[core])/(thin[core]@thin[core])
    err = np.linalg.norm(obs-norm*thin[core])/np.linalg.norm(obs)
    weak = np.average(g[inside],weights=s[inside])
    nu,s,b,g = [a[take] for a in (nu,s*norm,b,g)]
    a = d[take].copy()
    labels = a[["jl","kl","ju","ku"]].astype(str).agg("_".join,axis=1)
    a["key"] = labels
    idx = pd.factorize(labels)[0]
    design = np.eye(idx.max()+1)[idx]
    unit = np.ones(design.shape[1])
    cloud = y[0]-profile(x,p[0],nu,s,b,g,True)[0].sum(1)
    freq = 2*np.pi*np.fft.rfftfreq(len(x),.01)
    def other(pressure,factor):
        decay = np.exp(-freq*weak*factor*(pressure-p[0]))
        return np.fft.irfft(np.fft.rfft(cloud)*decay,n=len(x))[core]
    # Fit on 0.6 and 1.5 bar, reserving the entire 3 bar plane.
    def fit(subset,rest):
        target = np.array([y[i,core]-other(p[i],rest) for i in subset])
        noise = .002*target.max()+.012*abs(target)
        def residual(v):
            h = v[idx]
            z = [profile(x[core],p[i],nu,s,b,g*h) for i in subset]
            r = (np.array([f.sum(1) for f,_ in z])-target)/noise
            jac = np.vstack([(m/h)@design for _,m in z])/noise.ravel()[:,None]
            return np.r_[r.ravel(),(v-1.)/.45],np.vstack([jac,np.eye(len(v))/.45])
        sol = least_squares(lambda v:residual(v)[0],unit,jac=lambda v:residual(v)[1],
                            bounds=(.35,1.65),ftol=1.e-6)
        assert sol.success
        return sol.x,np.sqrt(np.diag(np.linalg.inv(sol.jac.T@sol.jac)))
    v,unc = fit([1,2],1.)
    first,_ = fit([1],.75)
    second,_ = fit([2],1.25)
    pred = y[3,core]-other(p[3],1.)
    def error(k,ten=False):
        return pred-profile(x[core],p[3],nu,s,b,g*k[idx],ten)[0].sum(1)
    before,after = error(unit,True),error(v,True)
    power = np.linalg.norm(y[3,core])
    summary = dict(site=site,T=t,lines=len(a),groups=len(v),thin=err,scale=norm,
        before=np.linalg.norm(before)/power,after=np.linalg.norm(after)/power,
        quadrature=np.linalg.norm(after-error(v))/power)
    # A per-group validation contrast leaves all other fitted groups fixed.
    old = profile(x[core],p[3],nu,s,b,g,True)[0]
    new = profile(x[core],p[3],nu,s,b,g*v[idx],True)[0]
    change = (new-old)@design
    gain = np.sum(change*(change+2*after[:,None]),axis=0)/power**2
    out = a.assign(site=site,T=t,S=s,factor=v[idx],err=unc[idx],first=first[idx],second=second[idx],
                   gain=gain[idx],thin=err,improved=summary["after"]<summary["before"])
    return out,summary


if __name__=="__main__":
    name,*targets = sys.argv[1:]
    d = transitions()
    z = dict(np.load("data/bt2_grid.npz"))
    rows,planes = [],[]
    for site in map(float,targets):
        x = z["nu"]
        region = abs(x-1.e4/site)<2.8
        a = d[abs(d.nu-1.e4/site)<4.]
        for i,t in enumerate(z["T"]):
            r,h = solve(x[region],z["xs"][i][:,region],z["P"],a,t,site)
            if len(r):
                rows.append(r)
                planes.append(h)
        print(site,len(rows),flush=True)
    out = pd.concat(rows)
    out["stable"] = ((out.thin<.05)&out.improved&(out.gain>0)&(out.err<.08)
                     &(abs(out.factor-out["first"])<.07)&(abs(out.factor-out.second)<.07))
    out.to_csv(name+"_fits.csv",index=False,float_format="%.11g")
    pd.DataFrame(planes).to_csv(name+"_planes.csv",index=False,float_format="%.11g")
