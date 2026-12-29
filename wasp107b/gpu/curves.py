"""Profile fits for reported abundances, temperature and upper depletion."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np

from grid import ROOT
from model import load, NAMES, HIGH, LOW
from observations import inputs, means, total, Observation, TARGETS
from retrieval import fit, factors, forward, BASE, index

SING = {"H2O":-1.85,"CO2":-3.33,"CO":-2.7,"CH4":-6.03,"SO2":-5.06}


def trace(obs,fn,best,targets,free=BASE):
    values = {}
    for key in targets:
        j = NAMES.index(key)
        free_now = tuple(k for k in free if k!=j)
        center = best.p[j]
        path = [(center,best.cost,best.status,best.optimality)]
        endpoints = {}
        for side,limit in ((-1,LOW[j]),(1,HIGH[j])):
            p = best.p.copy()
            step = 30. if j==1 else .20
            point = center
            stops = set((limit,))
            published = SING.get(key,482.)
            if (published-center)*side>0:
                stops.add(published)
            last = 0.
            while point!=limit:
                before,previous = point,p.copy()
                next_stop = min(stops,key=lambda x:abs(point-x))
                point = next_stop if abs(point-next_stop)<1.15*step else point+side*step
                stops.discard(point)
                p[j] = point
                trial = fit(obs,fn,p,free_now,name=f"{key}_{point:.4g}",tol=4.e-7)
                if not trial.status:
                    trial = fit(obs,fn,trial.p,free_now,name=key+"_retry")
                path.append((point,trial.cost,trial.status,trial.optimality))
                delta = trial.cost-best.cost
                p = trial.p.copy()
                for target in (1.,3.84146):
                    tag = f"{side}_{target}"
                    if delta>=target and tag not in endpoints:
                        # Evaluate near a crossing even when a long step brackets it.
                        endpoint = trial
                        if min(abs(last-target),abs(delta-target))>.08:
                            a = np.sqrt(max(last,0.))
                            fraction = (np.sqrt(target)-a)/(np.sqrt(delta)-a)
                            q = previous+(p-previous)*fraction
                            q[j] = before+(point-before)*fraction
                            endpoint = fit(obs,fn,q,free_now,name=f"{key}_crossing_{tag}",tol=4.e-7)
                            path.append((q[j],endpoint.cost,endpoint.status,endpoint.optimality))
                        endpoints[tag] = np.r_[endpoint.p,endpoint.y]
                if delta>5. and stops.issubset({limit}):
                    break
                if delta>5.:
                    step = abs(published-point)
                elif delta-last<.5:
                    step = min(step*1.5,65. if j==1 else 2.)
                last = delta
        values[key] = np.array(sorted(path))
        for label,entry in endpoints.items():
            values[key+"_"+label] = entry
    return values


def run(source,variant,released=None):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    r = dict(np.load(ROOT/source/"fits.npz"))
    g = inputs()
    c = total(g,variant)
    obs = means(g,c) if released is None else Observation(np.load(ROOT/released/"released.npy"),c,g["wave"],mask=g["use"])
    if source.startswith("iso"):
        from isotopes import load_iso
        art,_,_,predict = load_iso()
    else:
        art,_,_,predict = load()
    engine = jax.jit(predict)
    uniform = forward(engine,r["uniform_f"])
    best = fit(obs,uniform,r["uniform_p"],name="reference")
    vals = {}
    best.pack(vals,"reference")
    pc = float(r["cloud_bar"])
    pressure = np.asarray(art.pressure)
    for gas in TARGETS:
        low,high = LOW.copy(),HIGH.copy()
        # Challenge the fit with a ceiling on deep carbon enrichment.
        high[index(gas)+3] = np.log10(.02 if gas=="CO" else .001)
        for multiplier in (.04,.2,1.):
            key = gas+"_step_"+str(multiplier)
            f = factors(pressure,gas,"step",multiplier*pc)
            q = best.p.copy()
            q[3+index(gas)] += .4
            s = fit(obs,forward(engine,f),q,name=key,bounds=(low,high))
            s.pack(vals,key)
            vals[key+"_f"] = f
    np.savez(dest.with_name("profiles.npz"),**vals)
    vals.update(trace(obs,uniform,best,("T_mbar_K",*SING)))
    np.savez(dest.with_name("profiles.npz"),**vals)
    metrics = {k:dict(value=float(np.min(v[:,1])-best.cost),unit="chi2")
               for k,v in vals.items() if k in SING}
    dest.write_text(json.dumps(dict(summary="Nonlinear profile support mapped. Check open intervals and competing basins.",
                                   metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
