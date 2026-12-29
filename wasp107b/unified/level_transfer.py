"""Frozen F444W and MIRI test on additional posterior and fixed cases."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

from level_mix import records, level, test, U, read
from odds_table import supported
from solve import contamination

KEYS = ["F444W","MIRI"]


def load(job):
    if (U/job/"draws.npz").is_file():
        r = read(job,"reference")
        j = r["labels"].index("full/joint" if r["model"]=="weak" else "CO/full")
        with np.load(U/job/"draws.npz") as f:
            y,w = f["y"],np.exp(f["lw"][:,j])
            np.testing.assert_allclose(f["p"][:,6],np.log10(3.e-8))
        np.testing.assert_allclose([w.sum(),1./(w@w),w.max()],[1.,r["ess"][j],r["peak"][j]])
        valid = supported([r[k][j]for k in ("log_z","ess","peak","error")])
        return y.T,w,np.arange(len(w)).astype(str),valid
    rows = read(job,"scores")
    planets = {}
    with np.load(U/job/"fits.npz") as f:
        for k,r in rows.items():
            if "split" in k:
                continue
            p = np.array(r["p"])
            assert r["status"]>0 and r["optimality"]<20 and max(abs(p[15:20]))<.050001
            planets[k] = f[k+"_y"]/contamination(p,3400)
    return np.stack(list(planets.values()),axis=1),None,np.array(list(planets)),False


def limits(y):
    star = dict(np.load(U/"uIP/stellar.npz"))
    values,weights,quiet = [],{},[]
    for k in KEYS:
        d,s,u = level(k,star,y,y,weights)
        _,_,l = level(k,star,y,y,weights,reverse=True)
        np.testing.assert_allclose(u[:,2],-l[:,2])
        quiet.append(u[:,2])
        values.append(np.stack([-l[:,:2],u[:,:2]]))
    return np.stack(values),np.stack(quiet)


def run(refs,*jobs):
    dest = Path(os.environ["MCEG_RESULT"])
    original = records(refs.split(","))
    ref = read("uLevelMix","plans")["pair/0.0/1.0"]["outer"]
    w = np.array(ref["weights"])
    assert min(w)>0.
    sig = np.array([max(original[k][1])for k in KEYS])
    np.testing.assert_allclose(((w*sig)**2/ref["visits"]).sum(),1.)
    control = test(original,KEYS,0.,1.,True)
    np.testing.assert_allclose(control["weights"],w)
    np.testing.assert_allclose(control["cut"],ref["cut"])
    results,bank = {},{}
    for job in jobs:
        y,weights,names,valid = load(job)
        cells,quiet = limits(y)
        means = np.column_stack([w@quiet,w@cells[:,1,:,0],w@cells[:,1,:,1]])
        assert (np.diff(means,axis=1)>=-1.e-6).all()
        p = ndtr(means-ref["cut"])
        if weights is None:
            count = [len(p)]
            order = np.arange(len(p))
        else:
            order = np.argsort(-weights)
            count = [1,*list(np.searchsorted(weights[order].cumsum(),[.5,.95])+1),len(p)]
        trials = []
        for n in count:
            ix = order[:n]
            extreme = ix[p[ix].argmax(0)]
            trials.append(dict(n=int(n),error=p[ix].max(0),score=means[ix].max(0),
                               witness=names[extreme],fraction=(p[ix]>.01).mean(0)))
        results[job] = dict(trials=trials)
        if weights is not None:
            a = weights[:,None]*p
            risk = a.sum(0)
            fraction = a/risk
            peak,ess = fraction.max(0),1./(fraction*fraction).sum(0)
            results[job].update(average=risk,peak=peak,ess=ess,valid=valid&(peak<.1)&(ess>=100))
        bank[job] = cells[:,:,order,:]
        print(job,trials[-1]["error"],results[job].get("average"),flush=True)
    np.savez(dest.with_name("cells.npz"),**bank)
    dest.with_name("transfer.json").write_text(json.dumps(results,default=lambda x:x.tolist(),allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Errors at the eight and two thresholds. Quiet, feasible stellar maximum and upper bound. Keep both replications and all failed checks.")))


if __name__=="__main__":
    run(*sys.argv[1:])
