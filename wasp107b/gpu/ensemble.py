"""Can a fresh observation identify one of six prespecified profile spectra?"""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr,ndtri
from scipy.stats import beta

from forecast import ROOT,NOISE,read
from noise import chunks
from observations import Observation,inputs,total
from observing import SIZE,margin,count

STATES = ("uniform","COcap","COsector","CH4step","CH4sector","CH4power")
PAIRS = tuple(combinations(STATES,2))
REFINE = "--refine" in sys.argv
N = 8000000 if REFINE else 2000000


def axes(g):
    c = total(g,"correlated")
    obs = Observation(np.zeros(len(c)),c,g["wave"])
    base = read("fineIso/depths.npz")
    fine = read("superfineIso/depths.npz")
    cal = read("calibrated/calibration.npz")
    bound = json.loads((ROOT/"superfineIso/check.json").read_text())["line_budget"]
    q = np.linalg.qr(obs.white(np.column_stack([np.ones(len(c)),g["d"]])))[0]
    signals = {}
    for k in STATES:
        i = list(cal["names"]).index(k)
        y = np.column_stack([cal[v][:,i] for v in cal["variants"]])
        y = np.column_stack([y,y+(fine[k]-base[k])[:,None]])
        z = obs.white(y-base["uniform"][:,None])
        signals[k] = z-q@(q.T@z)
    columns,gaps = zip(*(margin(signals[a],signals[b]) for a,b in PAIRS))
    x = np.column_stack(columns)
    w = solve_triangular(obs.L.T,x,lower=False)
    np.testing.assert_allclose(w.T@np.c_[np.ones(len(c)),g["d"]],0.,atol=1.e-8)
    sigma = {k:np.sqrt(np.sum(w*(total(g,k)@w),axis=0)) for k in NOISE}
    extra = np.sum(w*((c-g["cov"])@w),axis=0)+np.sum((w.T@g["shared"])**2,axis=1)
    times = w.T@np.load("work/noise2/scores.npz")["score"]
    sigma["time"] = np.max([np.sqrt(np.sum(chunks(times,n)**2,axis=1)+extra) for n in (1,10,20,40,80)],axis=0)
    err = np.max(list(sigma.values()),axis=0)
    d = (np.asarray(gaps)-2.*bound*sigma["base"])/err
    assert min(d)>0.
    levels = []
    for j,(a,b) in enumerate(PAIRS):
        la = min(x[:,j]@signals[a])-bound*sigma["base"][j]
        lb = max(x[:,j]@signals[b])+bound*sigma["base"][j]
        np.testing.assert_allclose((la-lb)/err[j],d[j])
        levels.append((la,lb))
    return d,w,err,levels


def guaranteed(d,n):
    # Retain the true state and reject its five rivals. The two failure events
    # for the same pair are nested. Different pairs need not be independent.
    fail = np.maximum(SIZE,ndtr(-ndtri(SIZE)-d*np.sqrt(n)))
    return {k:1.-sum(p for p,edge in zip(fail,PAIRS) if k in edge) for k in STATES}


def validate(d,n,rng):
    # Protect all rejection and success bounds for both candidate costs.
    tail = .05/(2*(2*len(PAIRS)+2))
    def upper(c):
        return float(beta.ppf(1.-tail,c+1,N-c))
    k = -ndtri(SIZE)
    miss = dict.fromkeys(STATES,0.)
    counts = {}
    for (a,b),v in zip(PAIRS,d):
        limit = max(-k,k-v*np.sqrt(n))
        for u in (a,b):
            c = int(np.sum(rng.standard_normal(N)<limit))
            miss[u] += upper(c)
            counts[a+"-"+b+"_"+u] = c
    size = [int(np.sum(rng.standard_normal(N)<-k)) for _ in range(2)]
    return dict(prediction=guaranteed(d,n),lower={k:1.-p for k,p in miss.items()},
                null=size,size_bound=5.*max(map(upper,size)),failures=counts,n=N,tail=tail)


def run():
    out = Path(os.environ["MCEG_RESULT"])
    d,w,err,levels = axes(inputs())
    n = max(count(v) for v in d)
    while min(guaranteed(d,n).values())<(.801 if REFINE else .803):
        n += 1
    rng = np.random.default_rng(1076020+REFINE)
    trials = {i:validate(d,i,rng) for i in (n-1,n)}
    assert min(trials[n]["lower"].values())>.8 and trials[n]["size_bound"]<.01
    results = {"-".join(k):dict(d=v,n=count(v),noise=s,range_ends=y) for k,v,s,y in zip(PAIRS,d,err,levels)}
    print("Independent visits",n,trials[n]["lower"],"size",trials[n]["size_bound"],flush=True)
    print("Per pair",{k:v["n"] for k,v in results.items()},flush=True)
    np.savez(out.with_name("directions.npz"),pairs=PAIRS,weights=w)
    out.with_name("cost.json").write_text(json.dumps(dict(design=n,checks=trials,pairs=results),indent=2))
    out.write_text(json.dumps(dict(summary="Sufficient G395H count for retaining the true fixed spectrum and rejecting its five rivals. No new planet data.",
             metrics=dict(n=dict(value=n,unit="transits"),minimum=dict(value=min(trials[n]["lower"].values()),unit="probability")))))


if __name__=="__main__":
    run()
