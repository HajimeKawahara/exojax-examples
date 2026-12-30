"""Estimate conditional integration errors and test compression to the frozen filters."""
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
from methods.contrast_update.contrasts import update

from detail import Detail, paired
from measure import CASES
from posterior import draws, MODELS
from run import WORK
from score import read_forecast, table
from sensitivity import opened


def covariance(jobs, model, base, weight):
    """Delta-method covariance of log integrals with fixed fitted shells."""
    offset, cov = 0, np.zeros((6,6))
    for job in jobs:
        book = json.loads((WORK/job/"replay.json").read_text())[model]
        for j,block in enumerate(book["proposal"]):
            with h5py.File(WORK/block/f"{model}.h5") as f:
                a = f["sampler"].attrs
                count, log_v = a["shell_n"], a["shell_log_v"]
            assert min(count)>1
            v = np.repeat(log_v-np.log(count),count)
            part = slice(offset,offset+len(v))
            volume = base[part,j%2]+np.log(len(jobs))
            if "parts" in book:
                assert np.isfinite(volume).all() and np.all(volume<=v+1.e-8)
            else:
                np.testing.assert_allclose(volume,v,atol=1.e-8,rtol=0.)
            for shell in np.split(weight[part],np.cumsum(count)[:-1]):
                cov += len(shell)*np.cov(shell,rowvar=False)
            offset += len(v)
    assert offset==len(base)
    return cov


def evaluate(lock):
    out = Path(os.environ["W39_JOB"])
    root,t = opened()
    jobs,f = read_forecast(WORK/lock)
    d = Detail(t)
    saved = json.loads((root/"estimates.json").read_text())
    contrast = np.hstack((-np.eye(3),np.eye(3)))
    design = np.vstack((np.eye(6),contrast,contrast-contrast[0]))
    rows, tests, local = [], [], []
    for k,model in enumerate(MODELS):
        _,base,mu,ll,_ = draws(jobs,model)
        g = mu[:,:len(d.e)]
        est = paired(base,ll,d.log_update(t["yG"],g))
        np.testing.assert_allclose(est.log_z,saved[model]["z"],atol=1.e-8,rtol=0.)
        c = covariance(jobs,model,base,np.exp(est.log_weights))
        if k==0:
            full,full_cov = est,c
        for j,case in enumerate(CASES):
            vec = f["filters"][:,j,0]
            result = update(est.log_weights[:,j],vec@d(t["yG"]),g@(vec/d.e).T,
                            vec@vec.T,reference=est.log_weights[:,j+3])
            if k==0:
                tests.append(result)
                continue
            se = np.sqrt(np.diag(design@(c+full_cov)@design.T))
            pair = [j,j+3]
            ess = min(min(x.ess[pair]) for x in (full,est))
            peak = max(max(x.peak[pair]) for x in (full,est))
            odds = full.log_z-est.log_z
            change = odds[j+3]-odds[j]
            compact = tests[j].log_change-result.log_change
            rows.append((model,case,*se[[j,j+3,j+6,j+9]],ess,peak,compact,
                         change-compact,tests[j].kl,result.kl,min(tests[j].ess,result.ess)))
        if k==0:
            continue
        with np.load(WORK/"orth2/vectors.npz") as data:
            null,raw,clean = data[model]
        r = d(t["yG"]-null)
        local.append((model,np.linalg.norm(raw),np.linalg.norm(clean),
                      raw@r/np.linalg.norm(raw),clean@r/np.linalg.norm(clean)))
    table(out,"precision.csv","gas case se_lnK_B se_lnK_N se_update se_interaction min_ess peak "
          "five_filter_update omitted_update kl_full kl_omission min_filter_ess",rows)
    table(out,"directions.csv","gas distance projected_distance observed projected_observed",local)


if __name__=="__main__":
    evaluate(sys.argv[1])
