"""Apply ExoDepot log weight bounds to the 55 existing repeat forecasts."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from odds_table import read, U
from trial import digest

METHOD = U/"depot/methods/posterior_bounds/weights.py"
assert digest(METHOD)=="e2d3ffd355b45771502ab643966ebaafdc193f3272a52e188a289879228967c6"
sys.path.insert(0,str(U/"depot"))
from methods.posterior_bounds.weights import probability_bounds


def run():
    out = Path(os.environ["MCEG_RESULT"])
    old = read("uLinePower","costs")
    scale = [max(read("uReturn","return")["sd"].values()),read("uRepeatPair","repeat")["scale"]]
    bank = {}
    for src in old["domains"]:
        with np.load(U/src/"joint.npz") as f:
            for k in f.files:
                limits = f[k].max(1)[:,:,0]
                with np.load(U/k/"draws.npz") as a:
                    weights = a["lw"]
                for j,label in enumerate(read(k,"reference")["labels"]):
                    key = k+"/"+label
                    if key in old["views"]:
                        bank[key] = weights[:,j],limits
    assert len(bank)==len(old["views"])==55 and set(bank)==set(old["views"])
    reports = {}
    for idx,name in enumerate(("methane","pair")):
        for rho in (0.,.05):
            tag = f"{name}/{rho}/bound/all"
            ref = old["results"][tag]
            n = ref["n"]
            targets = np.array([.01,.19])
            def risk(step,error):
                sd = scale[idx]*np.sqrt(rho+(1.-rho)/step)
                cuts = [ref[k][step-1] for k in ("upper","lower")]
                worst = np.zeros(2)
                witness = ["",""]
                for key,(lw,s) in bank.items():
                    probs = ndtr((s[idx,:,None]-cuts)/sd)
                    for k,p in enumerate(probs.T):
                        value = probability_bounds(p,lw,error)[1]
                        assert value<=p.max()+1.e-12
                        if value>worst[k]:
                            worst[k],witness[k] = value,key
                if error==0.:
                    expected = [ref["size"][step-1],1.-ref["power"][step-1]]
                    np.testing.assert_allclose(worst,expected,atol=1.e-10,rtol=0.)
                return dict(upper=worst.tolist(),sources=witness,ratio=max(worst/targets))
            # No smaller count can pass any envelope containing the original weights.
            for step in range(1,n):
                assert risk(step,0.)["ratio"]>1.
            assert risk(n,0.)["ratio"]<=1.
            threshold = brentq(lambda x:risk(n,x)["ratio"]-1.,0.,10.,xtol=1.e-6)
            record = dict(initial=n,tolerance=threshold,limiting=risk(n,threshold),cases={})
            for delta in (.01,.10,.5,1.):
                series = []
                for step in range(n,101):
                    series.append(risk(step,delta))
                    if series[-1]["ratio"]<=1.:
                        break
                length = step if series[-1]["ratio"]<=1. else None
                record["cases"][str(delta)] = dict(count=length,series=series)
                print(tag,threshold,delta,length,series[0]["upper"],flush=True)
            reports[tag] = record
            out.with_name("bounds.json").write_text(json.dumps(reports,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Perturb the represented atmospheric probabilities before averaging false declarations and misses. Keep the original tests, views and stellar envelope fixed.")))


def limit():
    # The paired rule breaks at one nat even for feasible stellar spectra.
    key = "pair/0.05/bound/all"
    old = read("uWeightsBound","bounds")[key]["cases"]["1.0"]
    assert old["count"] is None
    src,law = old["series"][-1]["sources"][0].split("/")
    target = read("uRepeatPair","repeat")
    ref = read("uLinePower","costs")["results"][key]
    with np.load(U/"uLineProject/joint.npz") as f:
        states = f[src][1].max(0)
    with np.load(U/src/"draws.npz") as f:
        w = f["lw"][:,read(src,"reference")["labels"].index(law)]
    sd = target["scale"]*np.sqrt(.05+.95/np.r_[np.arange(1,101),np.inf])
    cut = np.array(ref["upper"])
    np.testing.assert_allclose((cut-target["score"])/sd,(cut[0]-target["score"])/sd[0])
    results = {}
    for label,score in zip(("bound","feasible","quiet"),states.T,strict=True):
        p = ndtr((score[:,None]-cut)/sd)
        floor = np.minimum(p[:,0],p[:,-1])
        np.testing.assert_allclose(floor,p.min(axis=1))
        worst = probability_bounds(floor,w,1.)[1]
        if label=="bound":
            np.testing.assert_allclose(probability_bounds(p[:,-2],w,1.)[1],old["series"][-1]["upper"][0])
        results[label] = worst
    out = Path(os.environ["MCEG_RESULT"])
    out.with_name("limit.json").write_text(json.dumps(dict(sample=src,view=law,lower=results)))
    out.write_text(json.dumps(dict(summary="One stress distribution for all positive counts. Per-planet lower false-alarm probabilities under 5% shared variance, maximized over a one-nat weight change.")))


if __name__=="__main__":
    (limit if sys.argv[1:] else run)()
