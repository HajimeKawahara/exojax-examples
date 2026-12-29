"""A second estimate of the methane deletion using full-model draws only."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from marginal import Atmosphere, LABELS, TEMPS, likelihood
from passbands import U
from reference import estimate, summarize
from strata import CAP


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    atm = Atmosphere(limit=1)
    terms = likelihood(96)
    arrays = {}
    for job in jobs:
        info = json.loads((U/job/"reference.json").read_text())
        assert info["model"]=="gas" and info["labels"]==LABELS
        with np.load(U/job/"draws.npz") as f:
            take = np.where(f["p"][:,6]<-10.)[0]
            prob = f["pi"][f["take"][take]]
            p,orig,w = [f[key][take] for key in ("p","ll","lw")]
        assert len(take) and p[:,6].min()>=-12.
        arrays[job] = (p,orig,w,prob,np.array(info["log_z"]),np.full_like(orig,np.nan))
    error = 0.
    for t in TEMPS:
        atm.load.cache_clear()
        for job,(p,orig,w,prob,z,delta) in arrays.items():
            rows = np.flatnonzero(p[:,1]==t)
            for i in rows:
                ref = np.asarray(terms(atm(p[i])))
                error = max(error,float(np.max(abs(ref-orig[i]))))
                assert error<1.e-6
                x = p[i].copy()
                x[6] = -30.
                delta[i] = np.asarray(terms(atm(x)))-ref
            print(job,t,len(rows),error,flush=True)
    records = {}
    prior = 2./(CAP[3]+12.)
    for job,(p,orig,w,prob,z,delta) in arrays.items():
        assert np.isfinite(delta).all()
        adjusted = w+z-np.log(prior)
        q,approx = summarize(adjusted+delta),summarize(adjusted)
        # The Poisson estimator expects mass before the inclusion correction.
        _,cov = estimate(adjusted+delta+np.log(prob)[:,None],prob)
        records[job] = dict(n=len(p),log_z=q.log_z.tolist(),bf=(z-q.log_z).tolist(),
                prior=prior,flat_error=(q.log_z-approx.log_z).tolist(),
                peak=q.peak.tolist(),ess=q.ess.tolist(),sd=np.sqrt(cov.diagonal()).tolist())
    result = dict(labels=LABELS,records=records,max_error=error)
    out.with_name("methane.json").write_text(json.dumps(result))
    out.write_text(json.dumps(dict(summary="Methane deletion via the low-abundance prior interval. Check conditional support before comparing against independent samples.")))


if __name__=="__main__":
    run(*sys.argv[1:])
