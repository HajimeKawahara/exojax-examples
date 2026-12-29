"""Check the stellar quadrature against dense, direct likelihood evaluations."""
import json
import os
from pathlib import Path
import time

import jax
import numpy as np

from marginal import LABELS, REMOVE, TEMPS, direct, free, likelihood, prior, selected
from passbands import U
from solve import best, contamination

STATES = {"gas":("uProfile","CS2+loss285"),"noCO":("uAblate","CS2+loss285+noCO"),
          "noCH4":("uAblate","CS2+loss285+noCH4"),"noCS2":("uProfile","plain+loss285")}


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    rng = np.random.default_rng(77189)
    test = {"labels":LABELS,"references":{}}
    states = []
    for model,(source,tag) in STATES.items():
        n = len(free(model))
        p = np.array([prior(u,model) for u in rng.random((2000,n))])
        assert p.shape==(2000,23) and set(p[:,1])==set(TEMPS)
        assert np.all((10.**p[:,3:10]).sum(1)+10.**p[:,22]<.5)
        if REMOVE[model]:
            assert (p[:,REMOVE[model]]==-30.).all()
        cluster = []
        for view in ("poly","pMeans","pSing"):
            job = "uSingStart" if view=="pSing" and model in ("gas","noCS2") else source
            if view=="pSing" and model=="noCO":
                job = "uLow"
            sol = best(job,view+tag)
            y = sol.y/contamination(sol.p,3400)
            cluster.append(direct(y,192))
            states.append((y,cluster[-1]))
        test["references"][model] = np.stack(cluster).max(0).tolist()
    sol = best("uNoise","noiseEdgeCS2+loss285+limited")
    np.testing.assert_allclose(sum(selected("Edge").costs(sol.y).values()),sol.chi,atol=1.e-5)
    y = sol.y/contamination(sol.p,3400)
    states.append((y,direct(y,192)))
    for order in (48,96,160):
        fn = likelihood(order)
        difference = np.stack([np.asarray(fn(y))-ref for y,ref in states])
        start = time.monotonic()
        values = [fn(y) for _ in range(50)]
        values[-1].block_until_ready()
        err = np.max(abs(difference),axis=0)
        ms = (time.monotonic()-start)*20.
        test[order] = dict(maximum=err.tolist(),milliseconds=ms)
        print(order,err.max(),ms,flush=True)
        out.with_name("quadrature.json").write_text(json.dumps(test))
    out.write_text(json.dumps(dict(summary="Direct check at thirteen atmospheres, eleven likelihoods per case. Quadrature discrepancies in natural log units.")))


if __name__=="__main__":
    run()
