"""Independent GS refits when reweighting cannot reach another reduction."""
import json
import os
from pathlib import Path
import sys
import time

import jax
import numpy as np

from alternate import Alternative, CROSSED, report, result
from detail import quantiles
from fit import STEPS
from measure import GASES
from model import MODELS, NAMES, load, transform
from run import WORK, digest
from sample import integrate
from score import table
from sensitivity import opened


def sample(name,seed,live,goal,*models):
    dest = Path(os.environ["W39_JOB"])
    begin = time.monotonic()
    _,t = opened()
    fit = Alternative(t,name)
    pilot = "altCross" if name in CROSSED else "alt1"
    previous = json.loads((WORK/pilot/"estimates.json").read_text())[name]
    forward,args = load("GS",STEPS[:2],("optG1","optS1"))
    predict = jax.jit(forward)
    record = dict(product=name,models={})
    for m in models or MODELS:
        shift = -np.round(previous[m]["z"],1)
        def evaluate(u):
            g,s = predict(transform(u,m),args)
            return fit(np.asarray(g)[None],np.asarray(s)[None])[0], []

        rng_seed = int(seed)+MODELS.index(m)
        print("Start",name,m,shift,flush=True)
        run = integrate(evaluate,shift,len(NAMES)-(m!="all"),seed=rng_seed,n_live=int(live),
                        n_eff=int(goal),checkpoint=dest/f"{m}.h5")
        sampler = run.sampler
        x,w,q = sampler.posterior()
        np.testing.assert_array_equal(x,run.points)
        volume = w+sampler.log_z-q
        np.testing.assert_allclose(volume,np.repeat(sampler.shell_log_v-np.log(sampler.shell_n),
                                                    sampler.shell_n),atol=1.e-8,rtol=0.)
        est = run.estimate
        file = dest/f"{m}.npz"
        np.savez(file,p=transform(x,m),log_base=volume)
        record["models"][m] = dict(n=len(x),calls=sampler.n_like,sha256=digest(file),
            z=est.log_z.tolist(),ess=est.ess.tolist(),peak=est.peak.tolist(),seed=rng_seed,
            shifts=shift.tolist(),steps=STEPS[:2])
        print("Done",name,m,sampler.n_like,len(x),np.round(est.log_z,3),np.round(est.ess),
              round(time.monotonic()-begin,1),flush=True)
        (dest/"sampling.json").write_text(json.dumps(record,indent=2))


def correct(*jobs):
    out = Path(os.environ["W39_JOB"])
    begin = time.monotonic()
    _,t = opened()
    assert len(jobs)>=2
    books = [json.loads((WORK/j/"sampling.json").read_text()) for j in jobs]
    name = books[0]["product"]
    assert all(b["product"]==name for b in books)
    assert all(b["models"].keys()==books[0]["models"].keys() for b in books)
    fit = Alternative(t,name)
    forward,args = load("GS",(1,1),("optG2","optS2"),verify=True)
    predict = jax.jit(forward)
    estimates,rows = {},[]
    for m in MODELS:
        if m not in books[0]["models"]:
            continue
        keep = []
        for j,b in zip(jobs,books):
            path = WORK/j/f"{m}.npz"
            assert digest(path)==b["models"][m]["sha256"]
            with np.load(path) as f:
                keep.append((f["p"],f["log_base"]))
        p = np.vstack([r[0] for r in keep])
        assert len(np.unique(p,axis=0))==len(p)
        base = np.concatenate([r[1] for r in keep])-np.log(len(jobs))
        run = np.repeat(np.arange(len(jobs)),[len(r[0]) for r in keep])
        ll = np.empty((len(p),2))
        print("Start",name,m,len(p),flush=True)
        for i in range(0,len(p),32):
            batch = [predict(x,args) for x in p[i:i+32]]
            g,s = [np.stack([np.asarray(x) for x in v]) for v in zip(*batch)]
            ll[i:i+len(batch)] = fit(g,s)
        estimates[m] = result(ll,base,run)
        if m=="all":
            for k,gas in enumerate(GASES,4):
                a,b = [quantiles(p[:,k],base+ll[:,i]) for i in range(2)]
                rows.append((gas,*a,*b,b[1]-a[1]))
        print("Done",name,m,np.round(estimates[m]["z"],3),np.round(estimates[m]["ess"]),
              round(time.monotonic()-begin,1),flush=True)
    report(out,{name:estimates})
    table(out,"abundance.csv","gas B16 B50 B84 N16 N50 N84 shift",rows)


if __name__=="__main__":
    {"sample":sample,"correct":correct}[sys.argv[1]](*sys.argv[2:])
