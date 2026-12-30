"""Retrospective design check using only the frozen binned posteriors."""
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from likelihood import training
from measure import CASES
from posterior import draws, MODELS
from run import WORK
from score import read_forecast, table

SIMULATIONS = 1024


def risk(log_w, pred, observations):
    """Return ESS quantiles and the fraction of unstable white-noise updates."""
    values = []
    for start in range(0,len(observations),32):
        y = observations[start:start+32]
        a = pred@y.T+(log_w-.5*np.sum(pred**2,axis=1))[:,None]
        a -= a.max(0)
        w = np.exp(a)
        w /= w.sum(0)
        values.append(np.column_stack((1./np.sum(w*w,axis=0),w.max(0))))
    ess, peak = np.vstack(values).T
    return (*np.quantile(ess,[.05,.5,.95]),np.mean((ess<200)|(peak>.05)))


def check(lock):
    out = Path(os.environ["W39_JOB"])
    jobs,f = read_forecast(WORK/lock)
    rng = np.random.default_rng(519274)
    e = training()["eG"]
    rows, full = [],[]
    for name in MODELS:
        _,base,mu,ll,_ = draws(jobs,name)
        for j,case in enumerate(CASES):
            use = np.isfinite(base[:,j])
            mass = (base+ll)[use,j]
            log_w = mass-logsumexp(mass)
            mat = f["filters"][:,j,0]
            white = np.linalg.solve(np.linalg.cholesky(mat@mat.T),mat)
            pred = mu[use,:len(e)]@(white/e).T
            idx = rng.choice(len(pred),SIMULATIONS,p=np.exp(log_w))
            own = pred[idx]+rng.standard_normal((SIMULATIONS,5))
            if name=="all":
                full.append(own)
            rows.append((name,case,*risk(log_w,pred,full[j]),*risk(log_w,pred,own)))
        print(name,flush=True)
    table(out,"risk.csv","model case full05 full50 full95 full_risk own05 own50 own95 own_risk",rows)


if __name__=="__main__":
    check(sys.argv[1])
