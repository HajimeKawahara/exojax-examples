"""Stress the existing methane test at additional physical predictions."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from hulls import support
from passbands import U, arrays, layout
from repeat_line import plan, read
from solve import contamination


def limits_for(h,y,ratios,use,blocked=None):
    stars = np.c_[np.ones(len(h)),1.+.05*(ratios[use]-1.)]
    def test(i,a):
        chord = stars
        if blocked is not None:
            chord = 1.+.05*(blocked[i,use]/a[:,None]-1.)
        return support(-h*a,stars,chord)[:2]
    low,feasible = -np.array([test(i,a) for i,a in enumerate(y[:,use])]).T[::-1]
    quiet = y[:,use]@h
    return np.column_stack([low,feasible,quiet])


def fixed_star(out,lookup,data,stars):
    cut = read("uReturn","return")["tests"]["all1.0"]["cutoffs"]["0.0"]
    q = stars.index(4400)
    records = {}
    for job,rows in lookup.items():
        a = data[rows]
        key = job+"/narrow"
        with np.load(U/job/"draws.npz") as f:
            w = np.exp(f["lw"])
        assert w.shape==(len(a),3)
        np.testing.assert_allclose(w.sum(0),1.)
        for file,y in (("bounds",a),("resolved",a[:,2:])):
            with np.load(U/"uColorDrop"/(file+".npz")) as saved:
                low,feasible,quiet = saved[key].T
            assert np.all(y.min((1,2,3))>=low-1.e-7)
            assert np.all(y.min((1,2,3))>=feasible-1.e-7)
            assert abs(y[:,:,q,q]-quiet[:,None]).max()<1.e-7
        size = lambda score:norm.cdf((cut["below"]-score)/cut["sd"])
        upper = read("uColorDropBounds","domain")["results"][key]["posterior"]["adverse_size"]
        risk = np.tensordot(w.T,size(a),axes=1)
        assert np.all(risk.max((1,2,3))<=np.asarray(upper)+1.e-7)
        records[job] = dict(n=len(a),size=risk.tolist(),minimum=a.min(0).tolist(),
                            labels=read(job,"reference")["labels"])
    result = dict(temperatures=stars,order=["posterior","grid","chord","disk"],results=records)
    out.with_name("fixed.json").write_text(json.dumps(result,allow_nan=False))
    return "Original five-visit methane rule with fixed stellar regions and a narrow response. Average over each four-visit omission posterior."


def run(mode,*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    old = read("uReturn","return")
    test = old["tests"]["all1.0"]
    cut = test["cutoffs"]["0.0"]
    scale = max(old["sd"].values())
    ix = layout()[0]["G395H"]
    g = arrays()[0]
    use = g["use"]
    with np.load(U/"uReturn/filter.npz") as f:
        h = f["weights"]
        np.testing.assert_allclose(f["wave"],g["wave"][use])
    colors = np.load(U/"uIP/stellar.npz")["ratios"][ix]
    records,limits,chosen,points,selected = {},{},[],[],[]

    def evaluate(name,y,ratios,weights=None):
        return summarize(name,limits_for(h,y,ratios,use),weights)

    def summarize(name,values,weights):
        low,feasible,quiet = values.T
        assert np.all(low<=feasible+1.e-9) and np.all(feasible<=quiet+1.e-9)
        at = low.argsort()
        prob = norm.cdf((cut["below"]-low)/cut["sd"])
        assert low.min()>cut["below"]
        r = dict(n=len(low),quiet=quiet.min(),low=low.min(),feasible=feasible.min(),
                 min_index=int(at[0]),worst_size=prob.max(),below=int((low<test["low"]).sum()),
                 witness=int((feasible<test["low"]).sum()))
        keep = set(at[:2])
        if weights is not None:
            np.testing.assert_allclose(weights.sum(0),1.,atol=1.e-7)
            r["posterior"] = dict(mean=quiet@weights,adverse_size=prob@weights,
                outside=(low<test["low"])@weights,witness=(feasible<test["low"])@weights)
            for w in weights.T:
                order = (-w).argsort()
                core = order[:np.searchsorted(np.cumsum(w[order]),.99)+1]
                keep.update(core[np.argsort(low[core])[:2]])
        records[name] = r
        limits[name] = values
        print(name,len(low),low.min(),feasible.min(),prob.max(),flush=True)
        return sorted(keep)

    for job in jobs:
        if mode=="reference":
            with np.load(U/job/"draws.npz") as f:
                y,p = f["y"],f["p"]
                take = evaluate(job,y[:,ix],colors,np.exp(f["lw"][:,:3]))
                for i in take:
                    chosen.append(job+"/"+str(i))
                    selected.append(y[i])
                    # The reference gas model ignores the two unused grain parameters.
                    q = p[i].copy()
                    q[20:22] = -30.,0.
                    points.append(q)
        elif mode in ("all","resolved"):
            file = "bounds.npz" if mode=="all" else "resolved.npz"
            with np.load(U/job/file) as spectra:
                for source in sorted({k.split("/")[0] for k in spectra.files}):
                    with np.load(U/source/"draws.npz") as f:
                        w = np.exp(f["lw"][:,:3])
                    rows = []
                    for k in spectra.files:
                        if k.startswith(source+"/"):
                            a = spectra[k]
                            summarize(k,a,w)
                            rows.append(a)
                    assert len(rows)==9
                    summarize(source+"/worst",np.min(rows,axis=0),w)
        elif mode=="stock":
            from response_power import VARIANTS
            with np.load(U/job/"forecasts.npz") as f, np.load(U/"uWeakShift/forecasts.npz") as st:
                for tag in VARIANTS:
                    assert f[tag].shape==(len(ix),12)
                    evaluate(job+"/"+tag,f[tag].T,st[tag])
        elif mode=="responses":
            from response_power import VARIANTS
            with np.load(U/job/"forecasts.npz") as f:
                for tag in VARIANTS:
                    evaluate(job+"/"+tag,f[tag+"_selected"],f[tag])
        elif mode=="fits":
            scores = read(job,"scores")
            keys = list(scores)
            with np.load(U/job/"fits.npz") as f:
                z = np.stack([f[k+"_y"]/contamination(np.array(scores[k]["p"]),3400) for k in keys])
            evaluate(job,z[:,ix],colors)
            records[job]["min_key"] = keys[records[job]["min_index"]]
        else:
            raise ValueError(mode)
    if chosen:
        out.with_name("manifest.json").write_text(json.dumps(dict(selected=chosen)))
        np.savez(out.with_name("planets.npz"),points=points,selected=selected)
    low = min([test["low"]]+[r["low"] for r in records.values()])
    gap = (low-old["score"])/scale
    n = plan(gap,np.random.default_rng(471193))
    sd = scale/np.sqrt(n["n"])
    r = dict(results=records,union_low=low,plan=n,below=low+sd*norm.ppf(.01),
             above=old["score"]-sd*norm.ppf(.01),power_at_original_n=norm.sf((cut["above"]-low)/cut["sd"]))
    np.savez_compressed(out.with_name("bounds.npz"),**limits)
    out.with_name("domain.json").write_text(json.dumps(r,allow_nan=False,default=lambda x:x.tolist()))
    out.write_text(json.dumps(dict(summary="Stress test of the original future methane filter. The finite set of sampled planets does not cover all physical possibilities.")))


if __name__=="__main__":
    run(*sys.argv[1:])
