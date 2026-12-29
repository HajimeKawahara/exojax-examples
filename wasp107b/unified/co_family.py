"""Conditional CO pressure discrimination with broader planetary backgrounds."""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from co_risk import MODELS, calibrate, wins
from co_cases import cases
from co_sets import families
from repeat import project, separate


def pair(z,groups,ids,obs,x,op,bank):
    a,b = (z[:,i] for i in ids)
    d = (a*a).sum(0)[:,None]+(b*b).sum(0)-2.*(a.T@b)
    i,j = np.unravel_index(d.argmin(),d.shape)
    dist = np.linalg.norm(a[:,i]-b[:,j])
    np.testing.assert_allclose(dist**2,d[i,j],atol=1.e-7)
    del d
    need = int(np.ceil(((norm.isf(.01)+norm.ppf(.81))/dist)**2))
    assert norm.cdf(dist*np.sqrt(need)-norm.isf(.01))>=.81
    assert norm.cdf(dist*np.sqrt(need-1)-norm.isf(.01))<.81
    if a.shape[0]>a.shape[1]+b.shape[1]:
        q,r = np.linalg.qr(np.hstack((a,b)),mode="reduced")
        l,m = np.split(r,[a.shape[1]],axis=1)
    else:
        q,l,m = None,a,b
    s = separate(l,m,np.eye(len(l)),tol=1.e-6,steps=150)
    np.testing.assert_allclose(np.linalg.norm(a@s.mixture_a-b@s.mixture_b),s.upper,atol=1.e-7)
    assert s.gap<=s.upper+1.e-6 and s.gap<=dist+1.e-6
    r = dict(status=s.status,lower=s.gap,upper=s.upper,closest=dist,necessary=need,
             pair=[list(groups[0])[i],list(groups[1])[j]])
    if s.weights is None:
        return r,None
    h = np.asarray(op.adjoint(s.weights if q is None else q@s.weights))
    np.testing.assert_allclose(h@x,0.,atol=1.e-6)
    np.testing.assert_allclose(h@obs.cov@h,1.,atol=1.e-7)
    t = h@bank
    lo,hi = t[ids[0]].min(),t[ids[1]].max()
    np.testing.assert_allclose(lo-hi,s.gap,atol=1.e-7)
    r.update(first=lo,second=hi)
    return r,h


def cuts(lo,hi):
    def rule(n):
        return calibrate(3,lo,hi,n**-.5)
    a,b = 0,1
    while rule(b).power.min()<.81:
        a,b = b,2*b
    while b-a>1:
        m = (a+b)//2
        if rule(m).power.min()<.81:
            a = m
        else:
            b = m
    return b,rule(b)


def risks(groups,score,cov,rule,n):
    out = {}
    for i,(d,v) in enumerate(zip(groups,score,strict=True)):
        p = wins(v,cov,rule,n)
        a,b = p[:,i],np.delete(p,i,axis=1).sum(1)
        out[MODELS[i]] = dict(power=a.min(),size=b.max(),
            worst_power=list(d)[a.argmin()],worst_size=list(d)[b.argmax()])
    return out

def evaluate(tag,seeds,mass,fixed,groups=None):
    if groups is None:
        groups = families(seeds,mass,fixed)
    count = list(map(len,groups))
    ids = np.split(np.arange(sum(count)),np.cumsum(count)[:-1])
    y = np.stack([p for d in groups for p in d.values()],axis=1)
    z,obs,x,op,bank = project(y,count[0],tag,"Mix-full",[])
    del y
    results = dict(count=count,pairs={})
    weights = []
    for i,j in combinations(range(3),2):
        t,w = pair(z,(groups[i],groups[j]),(ids[i],ids[j]),obs,x,op,bank)
        label = MODELS[i]+"-"+MODELS[j]
        results["pairs"][label] = t
        print(tag,seeds,mass,count,label,t["lower"],t["upper"],t["closest"],flush=True)
        if w is not None:
            weights.append(w)
    if len(weights)<3:
        return results,None
    w = np.stack(weights)
    c = w@obs.cov@w.T
    np.testing.assert_allclose(np.diag(c),1.,atol=1.e-7)
    means = (w@bank).T
    lo,hi = np.array([(r["first"],r["second"])for r in results["pairs"].values()]).T
    n,rule = cuts(lo,hi)
    tests = risks(groups,[means[k] for k in ids],c,rule,n)
    assert min(d["power"] for d in tests.values())>=.81-1.e-7
    assert max(d["size"] for d in tests.values())<=.01+1.e-7
    results.update(visits=n,limits=rule._asdict(),cov=c,inside=tests)
    if seeds=="A":
        from repeat import view
        ix = view(tag,"Mix-full")[0]
        other = families("B",mass,[])
        means = [(w@obs.observe(np.stack(list(d.values()),axis=1)[ix])).T for d in other]
        results["transfer"] = risks(other,means,c,rule,n)
    return results,w


def run(*fixed):
    dest = Path(os.environ["MCEG_RESULT"])
    data,weights = {},{}
    fits = {}
    if fixed:
        for check in ("admit","ordinary"):
            groups = [{} for _ in MODELS]
            for key,r,(y,_) in cases(fixed):
                if r["admit"] and r[check]:
                    groups[MODELS.index(r["profile"])][key] = y
            if all(groups):
                fits[check] = groups
    jobs = [("nine","",0.)]
    if fixed:
        jobs.extend((name,"",0.) for name in fits)
        jobs.extend([("A","A",.5),("both","AB",.5),("large","AB",.95),("fixed","AB",.95)])
    for name,seeds,m in jobs:
        for tag in ("native","means"):
            key = tag+"/"+name
            data[key],w = evaluate(tag,seeds,m,fixed if name=="fixed" else [],fits.get(name))
            if w is not None:
                weights[key] = w
            dest.with_name("plans.json").write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
            np.savez(dest.with_name("weights.npz"),**weights)
    dest.write_text(json.dumps(dict(summary="Quiet-star CO designs and individual-pair lower bounds over the reference weight cuts and admitted fixed cases. Free detector levels and slopes.")))


if __name__=="__main__":
    run(*sys.argv[1:])
