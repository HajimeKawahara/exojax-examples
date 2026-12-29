"""Exchange channel errors and correlations at the 528 shared centers."""
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from band_forecast import estimate, summarize, visit
from common import previous
from observations import Observation
from odds_table import compare, read, supported, U
from paired import columns


def views():
    old = {s:(i,v) for s,i,v in columns()}
    e = old["EEE"][1]
    step = 150.**2*np.outer(e.d,e.d)
    sigma,corr = {},{}
    for k in "ES":
        base = old[k*3][1].cov-step
        sigma[k] = np.sqrt(base.diagonal())
        corr[k] = base/np.outer(sigma[k],sigma[k])
    np.testing.assert_allclose(corr["S"],np.eye(528),atol=1.e-10)
    for a,b,c,d in product("ES",repeat=4):
        i,v = old[a+b+d]
        cov = corr[c]*np.outer(sigma[b],sigma[b])+step
        if b==c:
            np.testing.assert_allclose(cov,v.cov,rtol=1.e-12,atol=1.e-8)
        yield a+b+c+d,i,Observation(v.data,cov,v.wave,v.project)


def replay(job,obs):
    r = read(job,"reference")
    model = r["model"]
    old = previous("noCO" if model=="gas" else model,"uTableAll")[model].get(job)
    with np.load(U/job/"draws.npz") as f:
        y,pi = f["y"],f["pi"][f["take"]]
        m = r["labels"].index("Edge-means")
        anchor = f["lw"][:,m]+r["log_z"][m]
    rows = []
    for order in (96,192):
        l = np.stack([visit(y,i,v,order=order)[0] for _,i,v in obs],axis=1)
        if order==96:
            offset = anchor-l[:,0]
        samples,cov = estimate(l+(offset+np.log(pi))[:,None],pi)
        a = summarize(samples)
        rows.append(np.c_[a.log_z,a.ess,a.peak,np.sqrt(cov.diagonal())])
    delta = abs(rows[0]-rows[1]).max(0)
    assert delta[0]<1.e-6 and all(supported(x)==supported(y) for x,y in zip(*rows))
    err = []
    for (k,_,_),values in zip(obs,rows[0]):
        if k[1]!=k[2]:
            continue
        name = "Edge-means" if k=="EEEE" else "Edge-paired/"+k[0]+k[2:]
        if old is None:
            i = r["labels"].index(name)
            control = [r[j][i] for j in ("log_z","ess","peak","error")]
        else:
            control = old[name]
        err.append(abs(values[0]-control[0]))
        np.testing.assert_allclose(values,control,rtol=1.e-7,atol=1.e-6)
    assert len(err)==8 and max(err)<1.e-6
    print(job,model,len(y),max(err),delta,flush=True)
    return dict(model=model,n=len(y),error=max(err),change=delta.tolist(),
                values={k:x.tolist() for (k,_,_),x in zip(obs,rows[0])})


def report(jobs):
    groups = {}
    for job in jobs:
        for source,r in read(job,"errors").items():
            g = groups.setdefault(r["model"],{})
            assert source not in g
            g[source] = r["values"]
    gas = groups.pop("gas")
    assert len(gas)==7 and len(groups)==1
    model,drop = groups.popitem()
    assert len(drop)==4
    keys = [k for k in next(iter(gas.values())) if k.startswith("E")]
    direct = list(compare(gas,drop,[("S"+k[1:],k) for k in keys]))
    result = dict(model=model,direct=direct,paths={})
    for d in "ES":
        cols = [a+b+c+d for b,c,a in product("ES",repeat=3)]
        def kept(g):
            return [s for s,v in g.items() if all(supported(v[k]) for k in cols)]
        full,omit = kept(gas),kept(drop)
        row = dict(full=full,omission=omit)
        if full and omit:
            def effects(g,src):
                a = np.array([[g[s][k][0] for k in cols] for s in src])
                return np.diff(np.vstack([logsumexp(a,axis=0),a]),axis=1)[:,::2]
            u,v = effects(gas,full),effects(drop,omit)
            t = np.vstack([u[0]-v[0],(u[1:,None]-v[None,1:]).reshape(-1,4)])
            x,y,z,w = t.T
            for k,a in zip(("EE","ES","SE","SS","sd_first","sd_last",
                            "corr_first","corr_last","total"),(*t.T,z-x,w-y,y-x,w-z,w-x)):
                row[k] = dict(pooled=a[0],low=a[1:].min(),high=a[1:].max(),
                              stable=bool(min(len(full),len(omit))>=2 and np.ptp(a[1:])<.5))
            for k,first,last in (("sd",z-x,w-y),("corr",y-x,w-z)):
                row[k] = bool(all(np.all(h*(w-x)>.5*(w-x)**2) for h in (first,last)))
        result["paths"][d] = row
    return result


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    if sys.argv[1]=="compare":
        result = report(sys.argv[2:])
    else:
        obs = list(views())
        result = {job:replay(job,obs) for job in sys.argv[1:]}
    out.with_name("errors.json").write_text(json.dumps(result,default=lambda a:a.item(),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Separate marginal bin errors and correlations. Retain the detector prior. Use only supported, replicated contrasts.")))
