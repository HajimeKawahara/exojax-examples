"""Sample the narrow and wide posteriors separately when a shared mode is lost."""
import json
import os
from pathlib import Path
import sys
import time

import jax
import numpy as np
from nautilus import Sampler
from methods.shared_evidence.integrals import summarize
from scipy.special import logsumexp

from fit import STEPS
from likelihood import training, Binned
from model import transform, load, MODELS, NAMES
from run import WORK, digest


def separate(block, seed, live, goal, *models):
    # The temperature check targets each sampling directly, with no shared B/N proposal.
    sampling = block[-1] if block.endswith(("B","N")) else None
    if sampling:
        block = block[:-1]
    if block not in ("narrow", "wide"):
        raise ValueError(block)
    out = Path(os.environ["W39_JOB"])
    begin = time.monotonic()
    steps = STEPS
    optics = ("optG1","optS1","optM1")
    data = training()
    if sampling:
        from detail import Detail
        from sensitivity import opened
        root,data = opened()
        detail = Detail(data)
        observed = detail(data["yG"])
        steps = (8,16,16)
        optics = ("optGF","optSF","optMF")
    binned = Binned(data)
    guide, args = (load("G", steps[:1], optics[:1]) if block=="narrow" else load(steps=steps,optics=optics))
    predict = jax.jit(guide)
    summary = {}
    for model in models or MODELS:
        rng_seed = int(seed)+MODELS.index(model)
        if block=="wide" and sampling:
            initial = json.loads((root/"estimates.json").read_text())[model]
            shifts = -np.round(np.array(initial["z"]).reshape(2,3)[int(sampling=="N"),1:],1)
        elif block == "wide":
            pilot = json.loads((WORK/"pilot1/sampling.json").read_text())[model]
            shifts = -np.round(pilot["z"][1:],1)
        else:
            shifts = np.zeros(1)
        def target(u):
            y = tuple(map(np.asarray,predict(transform(u, model),args)))
            ll = binned(y)[-len(shifts):]
            if sampling=="N":
                v = detail(y[0])
                ll += v@(observed-.5*v)
            return (float(logsumexp(ll+shifts)), *ll)

        print("Start",model,shifts,flush=True)
        sampler = Sampler(lambda u:u, target, n_dim=len(NAMES)-(model!="all"),
                          n_live=int(live), n_batch=100, seed=rng_seed, resume=False,
                          filepath=out/f"{model}.h5")
        while not sampler.run(f_live=.005,n_eff=int(goal),discard_exploration=True,timeout=90.):
            print(model,sampler.n_like,round(sampler.n_eff),round(time.monotonic()-begin,1),flush=True)
        x,w,q,blobs = sampler.posterior(return_blobs=True)
        ll = np.column_stack([blobs[k] for k in blobs.dtype.names]) if blobs.dtype.names else blobs.reshape(len(x),-1)
        np.testing.assert_allclose(q, logsumexp(ll+shifts,axis=1),rtol=0.,atol=1.e-8)
        log_base = w+sampler.log_z-q
        np.testing.assert_allclose(log_base, np.repeat(sampler.shell_log_v-np.log(sampler.shell_n),
                                                       sampler.shell_n), atol=1.e-8, rtol=0.)
        est = summarize(ll+log_base[:,None])
        file = out/f"{model}.npz"
        np.savez(file,p=transform(x, model),log_base=log_base,guide=ll)
        summary[model] = dict(block=block,z=est.log_z.tolist(),ess=est.ess.tolist(),
                peak=est.peak.tolist(),n=len(x),calls=sampler.n_like,shifts=shifts.tolist(),
                seed=rng_seed,steps=steps,sha256=digest(file))
        if sampling:
            summary[model].update(sampling=sampling,optics=optics)
        else:
            summary[model]["best_chi"] = (-2*ll.max(0)).tolist()
        print("Done",model,sampler.n_like,len(x),np.round(est.log_z,3),
              np.round(est.ess),np.round(-2*ll.max(0),2),round(time.monotonic()-begin,1),flush=True)
        (out/"sampling.json").write_text(json.dumps(summary,indent=2))


if __name__ == "__main__":
    separate(*sys.argv[1:])
