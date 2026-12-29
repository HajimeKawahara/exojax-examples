"""Check sampled integrals with the reference ExoJAX atmosphere at every selected draw."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

D = Path("work/unified/depot/methods")
sys.path[:0] = [str(D/name) for name in ("shared_evidence","two_phase_sampling")]
from integrals import summarize
from poisson_totals import estimate, inclusion

from marginal import Atmosphere, LABELS, EXTERNAL, COMMON, FIFTH, DEPTH, TEMPS, likelihood, prior
from passbands import U


def run(source,budget,seed):
    dest = Path(os.environ["MCEG_RESULT"])
    start = time.monotonic()
    info = json.loads((U/source/"stats.json").read_text())
    labels = info["labels"]
    assert info["usable"] and info["explored"] and labels in (LABELS,EXTERNAL,COMMON,FIFTH,DEPTH)
    logz = np.array(info["log_z"])
    model = info["model"]
    with np.load(U/source/"posterior.npz") as a:
        raw = a["lw"]+logz
        np.testing.assert_allclose(summarize(raw).log_z,logz,atol=1.e-9,rtol=0.)
        w = np.exp(a["lw"])
        score = .5*w[:,:3].mean(1)+.5*w.mean(1)
        if "extra" in info:
            score = .50*score+.50*np.exp(a["extra_lw"]).mean(1)
        pi = inclusion(score,min(len(w),int(budget)))
        take = np.flatnonzero(np.random.default_rng(int(seed)).random(len(w))<pi)
        u,p,ll = [a[k][take] for k in ("u","p","ll")]
    print(source,len(w),len(p),"selected",flush=True)
    np.testing.assert_allclose(p,np.array([prior(x,model) for x in u]),rtol=1.e-12,atol=1.e-12)
    engine = Atmosphere(limit=1,model=model)
    terms = likelihood(96,external=labels==EXTERNAL,common=labels==COMMON,instrument="co" if labels==DEPTH else labels==FIFTH)
    values = np.empty_like(ll)
    rows = [None]*len(p)
    for t in TEMPS:
        ix = np.flatnonzero(p[:,1]==t)
        for i in ix:
            y = engine(p[i])
            values[i] = np.asarray(terms(y))
            rows[i] = np.asarray(y)
        print(t,len(ix),round(time.monotonic()-start,1),flush=True)
    spectra = np.stack(rows)
    assert np.isfinite(values).all() and np.isfinite(spectra).all()
    delta = values-ll
    grid = info.get("grid","Grid")
    if grid=="Grid":
        np.testing.assert_allclose(delta,0.,atol=1.e-7)
    corrected,cov = estimate(raw[take]+delta,pi[take])
    check,cov0 = estimate(raw[take],pi[take])
    est,test = summarize(corrected),summarize(check)
    overlap = np.minimum(np.exp(est.log_weights),np.exp(test.log_weights)).sum(0)
    np.savez(dest.with_name("draws.npz"),p=p,y=spectra,ll=values,lw=est.log_weights,
             take=take,pi=pi,change=delta,cov=cov,control_cov=cov0)
    data = dict(source=source,budget=int(budget),seed=int(seed),selected=len(p),
                original=len(w),grid=grid,model=model,labels=labels)
    for name,a in dict(log_z=est.log_z,ess=est.ess,peak=est.peak,overlap=overlap,
                       change=est.log_z-logz,selection=test.log_z-logz,
                       error=np.sqrt(cov.diagonal()),control_error=np.sqrt(cov0.diagonal())).items():
        data[name] = a.tolist()
        if name!="log_z":
            print(name,np.round(a,3),flush=True)
    dest.with_name("reference.json").write_text(json.dumps(data))
    dest.write_text(json.dumps(dict(summary="Re-evaluated "+str(len(p))+" draws from "+source+
        " with standard 48 layer ExoJAX. Conditional sampling errors exclude proposal and physical uncertainty.")))


if __name__=="__main__":
    run(*sys.argv[1:])
