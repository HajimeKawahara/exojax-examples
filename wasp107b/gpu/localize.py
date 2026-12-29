"""Locate exploratory gains and tensions in the part lost on compression."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from criteria import rate
from forecast import read
from noise import chunks
from observations import inputs, matched, means, Observation, total
from power import interval_sample


def analyze(g,c,y,f,states,changes,cut,collect=None):
    bins,cols = matched(g,cut)
    low = means(g,c,bins)
    raw = Observation(y,c,g["wave"],mask=cols)
    b = g["b"][bins][:,cols]
    x = raw.wave
    a = states["uniform"][cols]
    r = raw.data-a
    ref = {k:states[k] for k in ("noCO","noCH4","uniform_without_CO","uniform_without_CH4")}
    ref.update({k:f[k+"_y"] for k in ("ratio0.0-1.0","ratio1.0-0.0")})
    ref["MM"] = states["uniform"]+changes["uniform_MM"]
    delta = a[:,None]-np.stack(list(ref.values()),axis=1)[cols]
    wc = b@raw.cov
    def project(w):
        return w-b.T@low.solve(wc@w)
    w = project(raw.solve(delta))
    err = r-wc.T@low.solve(b@r)
    # Differences of inverse likelihood precisions give the conditional score.
    dx = delta-wc.T@low.solve(b@delta)
    contrib = w*(err[:,None]+dx/2.)
    point = (contrib.sum(0)-.5*(w*delta).sum(0))
    np.testing.assert_allclose(point,w.T@r,atol=1.e-7)
    sections = {"all":np.ones(len(x),bool),"guard":g["guard"][cols],
                "registered":g["eligible"][cols]}
    edges = [2.7,3.05,3.28,3.36,3.60,3.77,4.50,5.,5.4]
    sections.update({str(l)+"-"+str(h):(x>=l)&(x<h) for l,h in zip(edges,edges[1:])})
    family,results = [],{}
    for j,name in enumerate(ref):
        k = np.argsort(abs(contrib[:,j]))[-8:][::-1]
        table = dict(large=np.c_[g["col"][cols][k],x[k],contrib[k,j],err[k]].tolist(),regions={})
        for block,use in sections.items():
            if not use.any():
                continue
            v = w[:,j]*use
            family.append((name,block,v))
            table["regions"][block] = dict(gain=contrib[use,j].sum(),d2=v@delta[:,j])
        results[name] = table
    v = project(np.stack([a[2] for a in family],axis=1))
    np.testing.assert_allclose(wc@v,0.,atol=1.e-7)
    base = v.T@raw.cov@v
    jac = f["uniform_native_jac"][cols]
    forecast = v.T@jac@np.linalg.pinv(f["uniform_jac"],rcond=1.e-10)
    cov = base+forecast@forecast.T
    extra = v.T@(raw.cov-g["cov"][np.ix_(cols,cols)])@v
    shared = v.T@g["shared"][cols]
    extra += shared@shared.T
    z = v.T@np.load("work/noise2/scores.npz")["score"][cols]
    time = [np.sqrt(np.sum(chunks(z,n)**2,axis=1)+np.diag(extra)) for n in (1,10,20,40,80)]
    sigma = np.sqrt(np.diag(cov))
    good = sigma>.04
    samples = interval_sample(cov[np.ix_(good,good)],250000,np.random.default_rng(107421))
    largest = np.max(abs(samples)/sigma[good],axis=1)
    values = v.T@r
    if collect is not None:
        # Both masks use the same estimated state from all 528 means. Include
        # their covariance with the strict contrasts, with the fitted sign.
        full = means(g,c)
        a = forecast[:,:len(full.data)]@full.white(g["b"])
        a[:,cols] += v.T
        ext = forecast[:,len(full.data):]
        if cut==0.:
            np.testing.assert_allclose(a@c@a.T+ext@ext.T,cov,rtol=1.e-5,atol=1.e-7)
        ids = [f"{cut}_{k}_{block}" for keep,(k,block,_) in zip(good,family) if keep]
        collect.append((ids,values[good],a[good],ext[good]))
    for i,(name,key,_) in enumerate(family):
        v0 = results[name]["regions"][key]
        if good[i]:
            v0.update(z_fixed=values[i]/np.sqrt(base[i,i]),z_local=values[i]/sigma[i],
                      time_sd_ratio=(np.array(time)[:,i]/np.sqrt(base[i,i])).tolist(),
                      fwer=rate(largest>=abs(values[i])/sigma[i]))
    return dict(rows=results,tests=int(good.sum()),critical95=np.quantile(largest,.95))


def both(g,c,collect):
    labels = sum([x[0] for x in collect],[])
    observed,a,e = [np.concatenate([v[i] for v in collect]) for i in range(1,4)]
    series = a@np.load("work/noise2/scores.npz")["score"]
    shared = a@g["shared"]
    nominal = a@c@a.T+e@e.T
    extra = nominal-a@g["cov"]@a.T+shared@shared.T
    rng = np.random.default_rng(1074911)
    results = {}
    for length in (0,1,10,20,40,80):
        if length:
            b = chunks(series,length)
            cov = b@b.T+extra
        else:
            cov = nominal
        s = np.sqrt(np.diag(cov))
        z = observed/s
        draws = 40 if length==0 else 6
        maximum = np.concatenate([np.max(abs(interval_sample(cov,50000,rng))/s,axis=1) for _ in range(draws)])
        results[length] = {k:dict(z=x,sd=u,fwer=rate(maximum>=abs(x))) for k,x,u in zip(labels,z,s)}
        print(length,[(k,round(t["z"],3),round(t["fwer"]["hi"],4)) for k,t in results[length].items()
                      if k in ("0.0_noCH4_all","0.0_MM_all","0.99_noCH4_all")],flush=True)
    return results


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(out.parent.parent/"score/released.npy")
    states = read("superfineIso/depths.npz")
    f = read("isoMeans/fits.npz")
    changes = read("blend2/deltas.npz")
    records = {}
    collect = [] if "--paired" in sys.argv else None
    for cut in (0.,.99):
        t = analyze(g,total(g,"correlated"),y,f,states,changes,cut,collect)
        for key,table in t["rows"].items():
            a = table["regions"]["all"]
            print(cut,key,*(round(a[k],4) for k in ("gain","z_fixed","z_local")),round(a["fwer"]["estimate"],5))
        records[str(cut)] = t
    if collect is not None:
        records["paired"] = both(g,total(g,"correlated"),collect)
    out.with_name("regions.json").write_text(json.dumps(records,indent=2))
    out.write_text(json.dumps(dict(summary="Exploratory attribution under the uniform training model. No additional discovery tests.",
              metrics={k:dict(value=t["regions"]["all"]["z_local"],unit="sigma")
                       for k,t in records["0.0"]["rows"].items()})))
