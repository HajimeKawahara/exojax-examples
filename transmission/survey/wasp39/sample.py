"""Draw a common importance sample for the three binned likelihoods."""
import json
import os
from pathlib import Path
import sys
import time

import methods.shared_evidence as shared
import numpy as np
from scipy.special import logsumexp

from fit import evaluator, STEPS
from likelihood import Binned, training
from measure import CASES
from model import MODELS, NAMES, transform
from run import WORK, digest

sys.path.insert(0, next(iter(shared.__path__)))
from nautilus_runs import integrate


def sample(seed, live, goal, balance, *models):
    out = Path(os.environ["W39_JOB"])
    begin = time.monotonic()
    binned = Binned(training())
    guide = evaluator(STEPS)
    summary = {}
    for model in models or MODELS:
        rng_seed = int(seed) + MODELS.index(model)
        if balance == "fits1":
            ref = json.loads((WORK/balance/"centers.json").read_text())[model]
            shifts = .5*np.array([min(ref[k]["guide_chi"]) for k in CASES]) + [0.,3.,4.]
        else:
            ref = json.loads((WORK/balance/"sampling.json").read_text())[model]
            shifts = -np.round(ref["z"],1)
        count = 0
        def target(u):
            nonlocal count
            count += 1
            if count%5000 == 0:
                print(model,count,round(time.monotonic()-begin,1),flush=True)
            y = guide(transform(u,model))
            return binned(y), []

        print("Start",model,shifts,flush=True)
        run = integrate(target, shifts, len(NAMES)-(model!="all"), seed=rng_seed,
                        n_live=int(live), n_eff=int(goal), checkpoint=out/f"{model}.h5")
        sampler = run.sampler
        x, w, q = sampler.posterior()
        np.testing.assert_array_equal(x,run.points)
        # log(d prior / sampling intensity) is independent of the target likelihood.
        log_base = w + sampler.log_z - q
        np.testing.assert_allclose(log_base, np.repeat(sampler.shell_log_v - np.log(sampler.shell_n),
                                                       sampler.shell_n), atol=1.e-8, rtol=0.)
        est = run.estimate
        z, ess = est.log_z, est.ess
        np.testing.assert_allclose(logsumexp(z+shifts),sampler.log_z,atol=1.e-8,rtol=0.)
        path = out/f"{model}.npz"
        np.savez(path,p=transform(x,model),log_base=log_base,
                 guide=est.log_weights+z-log_base[:,None])
        summary[model] = dict(z=z.tolist(), shifts=shifts.tolist(), ess=ess.tolist(),
                              seed=rng_seed, calls=count, n=len(x), peak=est.peak.tolist(),
                              steps=STEPS, sha256=digest(path))
        print("Done",model,count,len(x),np.round(z,2),np.round(ess),round(time.monotonic()-begin,1))
        (out/"sampling.json").write_text(json.dumps(summary,indent=2))


if __name__ == "__main__":
    sample(*sys.argv[1:])
