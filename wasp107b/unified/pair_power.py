"""Compare posterior average error for two frozen future G395H tests."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

from band_forecast import estimate, summarize
from odds_table import read, supported, U


def nominal(jobs,domains=("uGasDomain","uVisitsDomain","uFocusDomain"),control="uRepeatPair"):
    x = {}
    for name in domains:
        with np.load(U/name/"bounds.npz") as a:
            x.update({job:-a[job] for job in a.files})
    with np.load(U/control/"bounds.npz") as a:
        assert set(a.files)==set(x)==set(jobs)
        return {job:np.stack([x[job],a[job]]) for job in jobs}


def forecast(domains):
    old = read("uReturn","return")
    pair = read("uRepeatPair","repeat")
    scale = np.array([max(old["sd"].values()),pair["scale"]])
    score = np.array([-old["score"],pair["score"]])
    refs = pair["reference"]
    tests = nominal(refs)
    if "uLineProject" in domains:
        extra = nominal(read("uLineRepeat","repeat")["reference"],("uLineDomain",),"uLineRepeat")
        assert not tests.keys() & extra.keys()
        tests.update(extra)
    for src in domains:
        if src.endswith("GuardProject"):
            k = src.removesuffix("Project")
            extra = nominal(read(k+"Repeat","repeat")["reference"],(k+"Domain",),k+"Repeat")
            assert not tests.keys() & extra.keys()
            tests.update(extra)
    if domains:
        done = set()
        for source in domains:
            with np.load(U/source/"joint.npz") as data:
                for job in data.files:
                    assert job not in done
                    y = data[job]
                    np.testing.assert_allclose(y[:,0],tests[job],atol=1.e-6,rtol=0.)
                    assert y.shape[1]==9
                    tests[job] = y.max(1)
                    done.add(job)
        assert done==set(tests)
    bank,exceed = {},{}
    for job,v in tests.items():
        assert np.all(np.diff(v,axis=-1)<=1.e-7)
        ref = read(job,"reference")
        with np.load(U/job/"draws.npz") as a:
            vals = v[1,:,1]>=score[1]
            if vals.any():
                exceed[job] = dict(count=int(vals.sum()),weight_log10=float(
                    logsumexp(a["lw"][vals],axis=0).max()/np.log(10.)),best_difference=float(
                    (a["ll"][vals]-a["ll"].max(0)).max()))
            w = a["lw"]
            kept = a["pi"][a["take"]]
            for j,k in enumerate(ref["labels"]):
                use = k in ("Edge-means","Edge-native","Edge-sing") or k.endswith("-omitG395H")
                if job.startswith(("uGradient","uInst")):
                    use = k.endswith("/joint") or k.startswith("CO/")
                if not use:
                    continue
                if supported([ref[t][j] for t in ("log_z","ess","peak","error")]):
                    bank[job+"/"+k] = (w[:,j],kept)
    # Use the same unfavorable response and star for all visits of a given planet.
    labels = list(bank)
    results,audit = {},[]
    for i,name in enumerate(("methane","pair")):
        for rho in (0.,.05):
            count = np.arange(1,101,dtype=float)
            if rho:
                count = np.r_[count,np.inf]
            sigma = scale[i]*np.sqrt(rho+(1.-rho)/count)
            cuts = np.stack([score[i]+sigma*ndtri(p) for p in (.19,.01)])
            for pos,side in enumerate(("bound","feasible")):
                saved = {}
                risk = []
                for key,(lw,pi) in bank.items():
                    limit = tests[key.split("/")[0]][i,:,pos]
                    saved[key] = limit
                    z = (limit[:,None,None]-cuts)/sigma
                    risk.append(np.einsum("i,ijk->jk",np.exp(lw),ndtr(z)))
                risk = np.stack(risk)
                for group in ("joint","external","all"):
                    use = [j for j,k in enumerate(labels) if group=="all" or
                           k.endswith(("-omitG395H","/dropG395H"))==(group=="external")]
                    worst = risk[use].max(0)
                    good = np.where((worst[0]<=.01)&(worst[1]<=.19))[0]
                    n = int(good[0]+1) if len(good) and good[0]<100 else None
                    tag = "/".join((name,str(rho),side,group))
                    results[tag] = dict(n=n,upper=cuts[0].tolist(),lower=cuts[1].tolist(),
                        size=worst[0].tolist(),power=(1.-worst[1]).tolist(),views=len(use))
                    if n:
                        for step in range(max(n-2,0),n):
                            for j in use:
                                key = labels[j]
                                lw,pi = bank[key]
                                z = (saved[key][:,None]-cuts[:,step])/sigma[step]
                                raw = np.column_stack([lw,lw[:,None]+log_ndtr(z)])
                                logs,cov = estimate(raw+np.log(pi[:,None]),pi)
                                s = summarize(logs)
                                np.testing.assert_allclose(np.exp(s.log_z[1:]),risk[j,:,step],atol=1.e-10)
                                for t,stat in enumerate(("size","miss"),1):
                                    error = np.sqrt(max(0.,cov[0,0]+cov[t,t]-2*cov[t,0]))
                                    audit.append(dict(case=tag,n=step+1,src=key,tail=stat,
                                        risk=risk[j,t-1,step],ess=s.ess[t],peak=s.peak[t],error=error))
                    print(tag,n,flush=True)
    out = Path(os.environ["MCEG_RESULT"])
    with out.with_name("boundary.csv").open("w") as f:
        t = csv.DictWriter(f,fieldnames=audit[0].keys())
        t.writeheader()
        t.writerows(audit)
    out.with_name("costs.json").write_text(json.dumps(dict(
        domains=domains,views=labels,examples=exceed,results=results),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Future repeat tests averaged over each fitted distribution. Protect each sampled state against stellar variation before averaging.")))


if __name__=="__main__":
    forecast(sys.argv[1:])
