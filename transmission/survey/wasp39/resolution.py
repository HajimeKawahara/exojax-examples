"""Compare bin widths and edges on the same opened G395H transit with SOSS."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from methods.shared_evidence.integrals import summarize
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from detail import Detail
from measure import bins
from posterior import draws, MODELS
from run import WORK
from score import table
from sensitivity import opened

RESOLUTIONS = (100,200,300,450,600,900,1350,1800,2700,3600,5400,10000)


def projections(t):
    for r in RESOLUTIONS:
        for phase in (0.,.25,.5,.75):
            j,a = bins(t["wG"],t["eG"],t["det"],r,phase)
            # In white coordinates each row is a unit vector proportional to 1/sigma.
            w = csr_matrix(np.sqrt(a))
            np.testing.assert_allclose(w.power(2).sum(1),1.,atol=1.e-12)
            if r==RESOLUTIONS[-1]:
                assert w.shape[0]==len(j)
            yield r,phase,w


def score(t,ops,jobs,name):
    _,base,mu,ll,run = draws(jobs,name)
    d = Detail(t)
    keep = np.isfinite(base[:,1])
    g = mu[keep,:len(d.e)]
    run = run[keep]
    initial = base[keep,1]+ll[keep,1]
    native = initial+d.log_update(t["yG"],g)
    y = t["yG"]/d.e
    mass = np.empty((len(g),len(ops)+1))
    mass[:,0] = native
    for i in range(0,len(g),512):
        part = slice(i,i+512)
        x = g[part]/d.e
        flat = native[part]-x@y+.5*np.einsum("ij,ij->i",x,x)
        for k,(r,phase,w) in enumerate(ops,1):
            p = (w@x.T).T
            mass[part,k] = flat+p@(w@y)-.5*np.einsum("ij,ij->i",p,p)
            if (r,phase)==(300,0.) or r==RESOLUTIONS[-1]:
                ref = initial if r==300 else native
                np.testing.assert_allclose(mass[part,k],ref[part],atol=1.e-8,rtol=0.)
    values = summarize(mass)
    reps = np.stack([logsumexp(mass[run==k],axis=0) for k in np.unique(run)])
    return values,reps


def evaluate(*jobs):
    out = Path(os.environ["W39_JOB"])
    _,t = opened()
    ops = list(projections(t))
    models = json.loads((WORK/jobs[0]/"replay.json").read_text())
    rows = []
    for name in (m for m in MODELS if m in models):
        est,rep = score(t,ops,jobs,name)
        print(name,est.log_z[0],flush=True)
        if name=="all":
            full,r0 = est,rep
            continue
        odds = full.log_z-est.log_z
        span = np.ptp((r0-rep)[:,0:1]-(r0-rep),axis=0)
        for k,(r,phase,w) in enumerate(ops,1):
            ess = min(min(x.ess[[0,k]]) for x in (est,full))
            peak = max(max(x.peak[[0,k]]) for x in (est,full))
            delta = odds[0]-odds[k]
            stable = ess>=200 and peak<=.05 and span[k]<=max(.5,.1*abs(delta))
            rows.append((name,r,phase,w.shape[0],odds[k],odds[0],delta,ess,peak,span[k],stable))
    table(out,"resolution.csv","gas R phase bins lnK_B lnK_N update min_ess peak replicate_span stable",rows)


if __name__=="__main__":
    evaluate(*sys.argv[1:])
