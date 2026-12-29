"""Compare passband shifts at the partial Q center under stored posterior weights."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from odds_table import supported
from q_coverage import columns, read, response, U


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    views = {k:(ix,v) for k,ix,v in columns() if k in ("EEE","SSS")}
    w = views["EEE"][1].wave
    q = (w>=3.28)&(w<=3.36)
    peak, = np.flatnonzero(abs(w[q]-3.31866)<.00001)
    difference = read("uLocalCase","changes")["ppm"]["local"][peak]
    assert 176<difference<178
    old = {}
    for job in jobs:
        rows = read(job,"changes")["response"]
        assert not rows.keys()&old.keys()
        old.update(rows)
    result = {}
    for job in [*old,"uVisitsARef","uVisitsBRef"]:
        r = read(job,"reference")
        store = {}
        with np.load(U/job/"draws.npz") as a:
            bounds = response(views,a["y"],q,store)
            mass = np.exp(a["lw"])
        if job in old:
            for f,b in bounds.items():
                for k in ("local","raw"):
                    np.testing.assert_allclose(b[k],old[job][str(f)][k],atol=1.e-7,rtol=0.)
        quiet = store[0.][peak]
        high = np.maximum.reduce(list(store.values()))[peak]
        def summarize(x):
            mid,upper = np.quantile(x,[.5,.95],method="inverted_cdf",weights=p)
            return [mid,upper,p@(x>=difference/2)]
        cases = {}
        for i,k in enumerate(r["labels"]):
            if k not in ("Edge-native","Edge-means","Edge-sing") and not k.endswith("-omitG395H"):
                continue
            p = mass[:,i]
            np.testing.assert_allclose([p.sum(),1./(p@p),p.max()],
                [1.,r["ess"][i],r["peak"][i]],atol=1.e-8,rtol=0.)
            ok = supported([r[x][i] for x in ("log_z","ess","peak","error")])
            cases[k] = dict(support=ok,high=summarize(high),quiet=summarize(quiet))
        assert len(cases)==3
        result[job] = dict(model=r["model"],cases=cases)
        print(job,[k for k,v in cases.items() if v["support"]],flush=True)
    out.with_name("weights.json").write_text(json.dumps(result,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Weighted passband shifts at 3.31866 microns after removing the adjacent trend. Retain trajectories separately.")))


if __name__=="__main__":
    run(*sys.argv[1:])
