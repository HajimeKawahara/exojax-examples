"""Nonlinear conditional replication of the post-release methane discrepancy."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.linalg import cholesky

from criteria import rate
from forecast import read, ROOT
from isotopes import load_iso
from observations import Conditional, Observation, inputs, total
from retrieval import fit, forward

TRUTH = ("uniform","CH4step","noCH4")
KEYS = ("uniform","noCH4","noCO")


def summarize(truth,values):
    costs = values["cost"]
    gain = costs[:,1:]-costs[:,:1]
    report = {}
    for key in TRUTH:
        rows = np.flatnonzero(truth==key)
        d = gain[rows]
        report[key] = dict(n=len(d),low_CH4=rate(d[:,0]<=gain[0,0]),high_CO=rate(d[:,1]>=gain[0,1]),
                both=rate((d[:,0]<=gain[0,0])&(d[:,1]>=gain[0,1])),
                below_means=rate(d[:,0]<7.88),
                gain=np.quantile(d,[.025,.16,.5,.84,.975],axis=0).tolist(),
                parameters=np.quantile(values["params"][rows,0],[.16,.5,.84],axis=0).tolist(),
                missing_solves=int(np.sum(values["status"][rows]==0)))
    return dict(real=gain[0].tolist(),trials=report)


def run(n,seed):
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    obs = Observation(np.load(ROOT/"score/released.npy"),c,g["wave"],mask=g["use"])
    ref = read("isoMeans/fits.npz")
    states = read("superfineIso/depths.npz")
    cond = Conditional(g,c,g["use"])
    rng = np.random.default_rng(seed)
    labels = np.tile(TRUTH,n)
    noise = cholesky(c,lower=True)@rng.normal(size=(len(c),len(labels)))
    draws = cond.project(noise)
    for key in TRUTH:
        draws[:,labels==key] += cond.mean(states[key])[:,None]
    np.testing.assert_allclose(g["b"][:,g["use"]]@draws,np.broadcast_to(g["u"][:,None],(528,len(labels))),
                               atol=1.e-6,rtol=0.)
    data = np.column_stack([obs.data,draws])
    truth = np.r_[np.array(["data"]),labels]
    _,_,_,pred = load_iso()
    engine = jax.jit(pred)
    models = {key:forward(engine,ref[key+"_f"]) for key in KEYS}
    history = dict(cost=[],params=[],status=[])
    for i,(source,depth) in enumerate(zip(truth,data.T)):
        obs.data = depth
        def estimate(key,start):
            label = f"{i}_{source}_{key}"
            q = fit(obs,models[key],start,ref[key+"_free"],name=label,tol=2.e-7)
            if not q.status:
                q = fit(obs,models[key],q.p,q.free,name=label+"_retry",tol=2.e-7)
            return q
        fits = [estimate(k,ref[k+"_p"]) for k in KEYS]
        for j in (1,2):
            if fits[j].cost<fits[0].cost+.05:
                p = fits[j].p.copy()
                p[3:10] = np.clip(p[3:10],-10.,-.51)
                p[7-j] = -8.
                trial = estimate("uniform",p)
                if trial.cost<fits[0].cost:
                    fits[0] = trial
        history["cost"].append([s.cost for s in fits])
        history["params"].append([s.p for s in fits])
        history["status"].append([s.status for s in fits])
        values = {key:np.array(v) for key,v in history.items()}
        np.savez(out.with_name("draws.npz"),truth=truth[:i+1],**values)
        if i>0 and i%3==0:
            print("Draws",i,"low methane counts",
                  [v["low_CH4"]["count"] for v in summarize(truth[:i+1],values)["trials"].values()],flush=True)
    report = summarize(truth,values)
    out.with_name("frequencies.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Full refits with 528 measured means held fixed. Check convergence and simulation intervals. Exploratory.",
        metrics={k:dict(value=v["low_CH4"]["estimate"],unit="frequency") for k,v in report["trials"].items()})))


if __name__=="__main__":
    run(int(sys.argv[1]),int(sys.argv[2]))
