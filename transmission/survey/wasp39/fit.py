"""Find pilot proposal centers using the binned data only."""
import json
import os
from pathlib import Path
import time

import jax
import numpy as np
from scipy.optimize import least_squares

from likelihood import Binned, training
from measure import CASES
from model import load, MODELS, transform, START, HIGH, LOW, NAMES

STEPS = (4,8,8)


def evaluator(steps):
    forward, args = load(steps=steps)
    fast = jax.jit(forward)
    def evaluate(p):
        return tuple(map(np.asarray, fast(p, args)))
    return evaluate


def main():
    out = Path(os.environ["W39_JOB"])
    start = time.monotonic()
    rng = np.random.default_rng(9017)
    data = training()
    binned = Binned(data)
    guide = evaluator(STEPS)
    exact = evaluator((1,1,1))
    centers = {}
    for model in MODELS:
        centers[model] = {}
        free = np.array(NAMES) != model
        last = (START-LOW)[free]/(HIGH-LOW)[free]
        for k, case in enumerate(CASES):
            def loss(u, fn=guide):
                spec = fn(transform(u, model))
                return np.concatenate(binned.residual(spec[:k+1]))

            def solve(u, fn, limit):
                def jac(x):
                    step = np.where(x>.99, -1., 1.)*.00012
                    base = loss(x, fn)
                    return np.array([(loss(x+dx, fn)-base)/h for dx,h in zip(np.diag(step), step)]).T
                return least_squares(loss,u,args=(fn,),jac=lambda x,_: jac(x),
                                     bounds=(0,1),max_nfev=limit,ftol=1.e-5)
            initial = [last, rng.uniform(.1,.9,len(last))]
            if model != "all":
                initial.append(np.array(centers["all"][case]["u"])[free])
            trials = [solve(u,guide,40) for u in initial]
            refined = solve(min(trials,key=lambda sol: sol.cost).x,exact,18)
            last = refined.x
            p = transform(last, model)
            pred = exact(p)
            diff = [(a-b)/data["e"+bnd] for a,b,bnd in zip(pred,guide(p),"GSM")]
            record = dict(u=last.tolist(), p=p[free].tolist(), chi=2*refined.cost,
                          guide_chi=[2*x.cost for x in trials],
                          bias_norm=[float(np.linalg.norm(v)) for v in diff])
            print(model,case,round(2*refined.cost,2),np.round(p,3),np.round(record["bias_norm"],2),
                  round(time.monotonic()-start,1),flush=True)
            centers[model][case] = record
            np.savez(out/f"{model}_{case}.npz",p=p,**dict(zip("GSM",pred)))
        (out/"centers.json").write_text(json.dumps(centers,indent=2))


if __name__ == "__main__":
    main()
