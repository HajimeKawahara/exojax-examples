"""Measured band contributions at the best fits with or without 10 ppm NH3."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from diagnose import deleted_blocks
from passbands import U
from prune import measurement
from solve import best


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    choices = {}
    for job in jobs:
        for key,fit in json.loads((U/job/"scores.json").read_text()).items():
            tag = key.rsplit("_",1)[0]
            choices.setdefault(tag,[]).append((fit["cost"],job))
    results = {}
    for tag,options in choices.items():
        cost,job = min(options)
        s = best(job,tag)
        assert s.status and s.optimality<5.
        np.testing.assert_allclose(s.cost,cost,rtol=0.,atol=1.e-6)
        view = tag.split("front")[0].split("uniform")[0]
        obs = measurement(view)
        q = obs.costs(s.y)
        np.testing.assert_allclose(sum(q.values()),s.chi,rtol=0.,atol=1.e-6)
        assert (s.p[8]==-5.) if tag.endswith("@10000") else (s.p[8]==-30.)
        blocks = {}
        for name,v in obs.obs.items():
            if name in ("F322W2","G395H"):
                bands = [(2.92,3.08)]
            elif name=="MIRI":
                bands = [(8.,10.),(10.,11.)]
            else:
                continue
            r = v.data-v.observe(s.y[obs.ix[name]])
            windows = [np.flatnonzero((v.wave>=lo)&(v.wave<=hi)) for lo,hi in bands]
            scores = deleted_blocks(r,obs.design[name],v.L,windows)
            for interval,rows,z in zip(bands,windows,scores,strict=True):
                assert z.chi2<=q[name]+1.e-6
                blocks[f"{name}@{interval[0]}"] = dict(q=z.chi2,n=len(rows),logp=z.logpdf)
        levels = {k:v.tolist()for k,v in obs.offsets(s.y).items()}
        results[tag] = dict(source=job,cost=cost,t=s.p[1],q=q,blocks=blocks,
                            levels=levels,ch4=10.**(s.p[6]+6))
    for k,b in results.items():
        if not k.endswith("@10000"):
            continue
        a = results[k.removesuffix("@10000")]
        for name,r in b["blocks"].items():
            prev = a["blocks"][name]
            np.testing.assert_allclose(r["q"]-prev["q"],2*(prev["logp"]-r["logp"]),atol=1.e-6)
    out.with_name("bands.json").write_text(json.dumps(results,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Conditional band costs at fixed fitted predictions with the calibration terms inferred from the complement.")))


if __name__=="__main__":
    run(*sys.argv[1:])
