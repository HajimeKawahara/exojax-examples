"""Condition CO and methane shape responses on the rest of the order."""

import sys

import numpy as np
import pandas as pd

from exojax.utils.information import orthramp,orthramp_gaussian
from rr_science import C

GLOBAL = ["column","width","pressure","spin","blur","low_ch4","switch"]
NEAR = ["co_weak","co_sharp","weaken","sharpen"]
SITES = (2.34465,2.34201,2.32392,2.32248,2.303749,2.29338,2.29393)


def project(d,use,columns,degree):
    n = int(use.sum())
    size = max(64,1<<(n-1).bit_length())
    w = d["white"](use)
    def pad(a):
        return np.pad(w(a),[(0,size-n),(0,0)][:a.ndim])
    x = d["x"]
    x = (x-x[use].mean())/np.ptp(x[use])
    b = np.polynomial.legendre.legvander(x,degree)
    j = np.column_stack([b*d["pred"][:,None],d["shift"]])
    a = orthramp(pad(d["resid"]),pad(j),pad(columns),np.ones(size))
    return np.asarray(a["normal_residual"]),np.asarray(a["normal_responses"])


def condition(x,y,scale):
    cov = np.linalg.inv(np.eye(x.shape[1])/scale**2+x.T@x)
    return cov@(x.T@y),np.linalg.cholesky(cov)


def controls(d,modes):
    use = d["train"]&(d["tr"]>=.85)
    block = (d["x"]//200).astype(int)%2
    fits = []
    for mask in (use,use&(block==0),use&(block==1)):
        if mask.sum()<32:
            return []
        fits.append(project(d,mask,modes,6))
    for scale in (.5,1.,2.):
        params = [condition(x,y,scale) for y,x in fits]
        cv = 0.
        for j in (1,2):
            y,x = fits[j]
            a = x@params[3-j][0]
            cv += a@(2.*y-a)
        yield scale,cv,*params[0]


def test(d,key,t,labels):
    if t not in SITES:
        return pd.DataFrame(),[]
    g = d["response"]
    shared = GLOBAL+[k for k in g if k.startswith("blend_") and not
                     k.startswith(("blend_width","blend_methane"))]
    modes = np.column_stack([*[g[k] for k in shared],d["control"][:,:6]])
    if "offsite" not in d:
        d["offsite"] = list(controls(d,modes))
    v = d["x"]-C*np.log(t)
    high = d["good"]&(d["tr"]>=.85)
    windows = dict(single=abs(v)<=50.)
    if t==2.29338:
        windows["both"] = (v>=-50.)&(v<=C*np.log(2.29393/t)+50.)
    summaries,rows = [],[]
    for win,mask in windows.items():
        use = mask&high
        core = high&(abs(v)<=6.)
        if use.sum()<16 or core.sum()<2:
            continue
        chain = t in (2.32248,2.303749)
        names = ["lab","weaken","sharpen","co_weak","co_sharp"]
        if chain:
            names += ["linked","network","remove"]
        # A Gaussian mode represents the tabulated perturbation, not a
        # measured one-sigma error. Vary the prior and free the local blends.
        near = np.column_stack([g[k] for k in NEAR])
        common = dict(**key,target=t,window=win,core=int(core.sum()))
        def center(a):
            return np.mean(a[core]/(d["tr"][core]*d["contrast"]))
        y,x = project(d,use,np.column_stack([modes,near,*[g[k] for k in names]]),1)
        base,nuisance,tests = np.split(x,[modes.shape[1],modes.shape[1]+len(NEAR)],axis=1)
        for scale,cv,mu,L in d["offsite"]:
            params = {k:mu[j] for j,k in enumerate(GLOBAL)}
            params.update({"sd_"+k:np.linalg.norm(L[j]) for j,k in enumerate(GLOBAL)})
            summaries.append(dict(**common,scale=scale,cv=cv,obs=center(d["resid"]),
                predicted=center(modes@mu),**params))
            prediction = base@mu
            cov = base@L
            cases = dict(transfer=(y-prediction,cov),prior=(y,scale*base))
            if scale==1.:
                cases["local"] = y-prediction,np.column_stack([cov,nuisance])
                cases["free"] = y-prediction,cov
            for scenario,(resid,ctrl) in cases.items():
                free = nuisance if scenario=="free" else np.empty((len(y),0))
                result = orthramp_gaussian(resid,free,tests,np.ones(len(y)),gaussian_modes=ctrl)
                for j,k in enumerate(names):
                    if k in NEAR and scenario in ("local","free"):
                        continue
                    q,h = float(result["q"][j]),float(result["score"][j])
                    rows.append(dict(**common,scale=scale,scenario=scenario,proposal=k,
                                     change=center(g[k]),gain=2*h-q,q=q,score=h))
    return pd.DataFrame(summaries),rows


if __name__=="__main__":
    name,m,*args = sys.argv[1:]
    if m=="eso":
        from eso_science import run
        run(name,"condRZ",[31,32],[60000],True,test)
    else:
        from rr_heads import run
        labels = ["flux",*GLOBAL,*NEAR,"lab","linked","network","remove"]
        run(name,"condRZ",int(m),labels,args,test)
