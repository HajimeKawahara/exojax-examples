"""Propagate the four-visit atmosphere into the existing G395H line tests."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import log_ndtr, logsumexp

from band_forecast import estimate, summarize
from marginal import direct, EXTERNAL, likelihood, selected, spots
from native import conditional, filters, stellar
from orthogonal import clean
from passbands import U, VISITS
from solve import contamination


def read(job,name):
    return json.loads((U/job/(name+".json")).read_text())


def check():
    """Check offsets from the four-visit fits and recover both earlier calculations."""
    dest = Path(os.environ["MCEG_RESULT"])
    for label in EXTERNAL:
        assert set(selected(label).obs)==set(VISITS[1:])
    old = read("uStorage","storage")["comparison"]
    from storage import archive
    joint = likelihood(96)
    err = max(np.max(abs(np.asarray(joint(y))+old[k]["log_change"]-old[k]["ll"]))
              for k,_,y in archive())
    assert err<1.e-6
    planets,keys,main = [],[],[]
    for job in ("uNoGMix","uNoGTransfer"):
        with np.load(U/job/"fits.npz") as a:
            for key,r in read(job,"scores").items():
                assert set(r["chi"])==set(VISITS[1:]) and r["p"][15]==0.
                planets.append(a[key+"_y"]/contamination(np.array(r["p"]),3400))
                keys.append(job+"/"+key)
                main.append(key.rsplit("_",1)[0].endswith("CS2+loss285+limited"))
    assert sum(main)==14 and len(keys)==70
    y = np.stack(planets)
    exact = np.stack([direct(z,384,EXTERNAL) for z in y])
    errors = {"original":err,"direct192":np.max(abs(exact-[direct(z,192,EXTERNAL) for z in y]))}
    for svd in (True,False):
        terms = likelihood(96,svd=svd,external=True)
        errors["svd" if svd else "reference"] = np.max(abs(exact-np.stack([terms(z) for z in y])))
    obs,op = conditional()
    names,W,_ = filters(obs,op)
    lp,pred = stellar(y,obs,op,W,192)
    target = read("uFourPred","g395h")["rows"]
    dev = W@obs.data-pred
    weights = np.exp(lp[:,:,1]-logsumexp(lp[:,:,1],axis=1,keepdims=True))
    errors["point"] = np.max(abs(np.einsum("ij,ijk->ik",weights,dev)-
        np.array([[target[k]["lines"][s]["residual"] for s in names] for k in keys])))
    print(errors,flush=True)
    assert max(errors.values())<1.e-6
    refs = {"gas":exact[main].max(0).tolist()}
    dest.with_name("quadrature.json").write_text(json.dumps(dict(
        labels=EXTERNAL,references=refs,errors=errors)))
    dest.write_text(json.dumps(dict(summary="Checked the four-visit stellar integrals, original likelihood and 70 fixed forecasts. Offsets use the external visits alone.")))


def predict(source,order,mode="single",atoms=None,weights=None):
    dest = Path(os.environ["MCEG_RESULT"])
    ref = read(source,"reference")
    assert read(ref["source"],"stats")["done"]
    assert atoms or ref["labels"]==EXTERNAL
    with np.load(U/source/"draws.npz") as a:
        p,y,lw = a["p"],a["y"],a["lw"]
        pi = a["pi"][a["take"]]
        labels = EXTERNAL
        if atoms=="focused":
            assert mode=="pairs"
            labels = ["Edge-means"]
            lw = lw[:,[ref["labels"].index(labels[0])]]
        elif atoms:
            assert mode=="pairs"
            labels = ["Mix-means","Transfer-means","Edge-means"]
            assert [ref["labels"][i] for i in (4,1)]==labels[1:]
            with np.load(U/atoms/"draws.npz") as b:
                np.testing.assert_array_equal(a["take"],b["take"])
                lw = np.column_stack([lw[:,1]+b["shift"],lw[:,4],lw[:,1]])
                lw -= logsumexp(lw,axis=0)
    if weights is not None:
        assert atoms is None
        labels,lw = weights
    obs,op = conditional()
    names,W,_ = filters(obs,op)
    extra,V,c,*_ = clean(obs,op)
    if mode=="pairs":
        from orthogonal import line_pairs
        names,W = line_pairs(obs,extra,V,c)
    else:
        assert mode=="single"
        W = np.vstack([W,V[:11]])
        names += ["clean_"+s for s in extra[:11]]
        assert len(W)==23
    lp,pred = stellar(y,obs,op,W,int(order))
    star = lp[:,:,1] if atoms else spots(int(order))[1][None,:]
    star = (star-logsumexp(star,axis=1,keepdims=True))[:,:,None]
    d = W@obs.data-pred
    mean = (np.exp(star)*d).sum(1)
    second = (np.exp(star)*d*d).sum(1)
    lo = logsumexp(star+log_ndtr(d),axis=1)
    hi = logsumexp(star+log_ndtr(-d),axis=1)
    np.testing.assert_allclose(np.logaddexp(lo,hi),0.,atol=1.e-10)
    rows = {}
    for label,m in zip(labels,lw.T,strict=True):
        w = np.exp(m)
        mu = w@mean
        sd = np.sqrt(1.+w@second-mu**2)
        cdf = w@np.exp(lo)
        tail = np.where(cdf<.5,lo,hi)
        raw = np.column_stack([m,m[:,None]+tail])
        values,cov = estimate(raw+np.log(pi[:,None]),pi)
        result = summarize(values)
        np.testing.assert_allclose(result.log_z[0],0.,atol=1.e-8)
        err = np.sqrt(np.maximum(0.,cov[0,0]+np.diag(cov)-2.*cov[0]))
        records = {}
        for i,name in enumerate(names):
            prob = 2.*np.exp(result.log_z[i+1])
            records[name] = dict(residual=mu[i],sd=sd[i],score=mu[i]/sd[i],
                p=prob,bound=min(1.,(64 if mode=="pairs" else 12 if i<12 else 11)*prob),ess=result.ess[i+1],
                peak=result.peak[i+1],error=err[i+1])
        rows[label] = dict(lines=records,temperature=w@p[:,1],
            log_co_ratio=w@(p[:,5]-p[:,4]),above=w@(p[:,6]>=-6.))
        print(label,[(s,round(records[s]["score"],3),round(records[s]["bound"],4))
                     for s in (("CH4","CO","clean_CH4Only","clean_COOnly") if mode=="single" else ("H2OOnly","H2O-CH4","H2O-CO"))],flush=True)
    if weights is not None:
        return rows
    dest.with_name("forecast.json").write_text(json.dumps(dict(
        source=source,order=int(order),results=rows),allow_nan=False))
    info = "four visits and means" if atoms else "four visits and stellar prior"
    dest.write_text(json.dumps(dict(summary="Predict G395H lines given "+info+". Reused data.")))


def odds(jobs):
    import csv
    from odds_table import compare

    dest = Path(os.environ["MCEG_RESULT"])
    groups = {"gas":{},"noCH4":{}}
    seeds = set()
    for job in jobs:
        r = read(job,"reference")
        a = read(r["source"],"stats")
        assert a["done"] and a["usable"] and r["labels"]==EXTERNAL and a["seed"] not in seeds
        seeds.add(a["seed"])
        groups[r["model"]][job] = dict(zip(EXTERNAL,np.stack(
            [r[k] for k in ("log_z","ess","peak","error")],axis=1)))
    with (U/"uTableMethane/comparisons.csv").open() as f:
        earlier = {r["view"]:r for r in csv.DictReader(f) if r["model"]=="noCH4" and not r["relative_to"]}
    results = {}
    for d in compare(groups["gas"],groups["noCH4"],[(k,"") for k in EXTERNAL]):
        law = d["view"].split("-")[0]
        steps = {}
        for name in ("native","means","sing"):
            t = earlier[law+"-"+name]
            if not t["pooled"] or d["pooled"] is None:
                continue
            # Independent runs. Both extremes of the Cartesian product are attained.
            lo,hi = float(t["low"])-d["high"],float(t["high"])-d["low"]
            steps[name] = dict(pooled=float(t["pooled"])-d["pooled"],low=lo,high=hi,
                stable=d["stable"] and t["stable"]=="True" and hi-lo<.5)
            assert abs((hi-lo)-float(t["pair_range"])-d["pair_range"])<1.e-8
        results[law] = dict(four=d,returning=steps)
    dest.with_name("odds.json").write_text(json.dumps(results,indent=2,allow_nan=False,default=lambda x:x.item()))
    dest.write_text(json.dumps(dict(summary="Methane log factors without G395H and the updates from the full visit. Check endpoint and joint support separately.")))


if __name__=="__main__":
    if len(sys.argv)==1:
        check()
    elif sys.argv[1]=="odds":
        odds(sys.argv[2:])
    else:
        predict(*sys.argv[1:])
