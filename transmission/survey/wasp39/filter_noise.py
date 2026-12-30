"""Sensitivity of the frozen GS projections to noise across neighboring columns."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, softmax
from methods.conditional_spectra.conditional import Conditional

from likelihood import OFFSET
from noise import covariance, segments
from posterior import draws, MODELS
from run import WORK
from score import read_forecast, table
from sensitivity import opened


def condition(t, basis, rho, scale):
    nb = len(t["B"])
    group = segments(t["wG"],t["dG"])
    c = covariance(t["eG"]*scale,group,rho)
    c += OFFSET**2*np.equal.outer(t["det"],t["det"])
    a = basis@c@basis.T
    # Fit all bin means, then condition all 15 frozen filters on those means.
    op = Conditional((a+a.T)/2.,np.eye(len(a))[:nb],np.arange(len(a))>=nb)
    assert op.bin_rank==nb and op.rank==len(a)-nb
    return op


def evaluate(lock,*updates):
    root,t = opened()
    jobs,f = read_forecast(WORK/lock)
    n,nb = len(t["eG"]),len(t["B"])
    basis = np.vstack((t["B"],f["filters"][:,1].reshape(-1,n)/t["eG"]))
    settings = {"base":(0.,1.),"AR-10":(-.10,1.),"AR15":(.15,1.),"AR25":(.25,1.),"G115":(0.,1.15)}
    ops = {k:condition(t,basis,*v) for k,v in settings.items()}
    with (root/"scores.csv").open() as h:
        original = {r["gas"]:r for r in csv.DictReader(h) if r["case"]=="GS"}
    controls,rows = {},[]
    covered = json.loads((WORK/updates[0]/"replay.json").read_text()) if updates else {}
    assert not updates or (len(updates)==2 and "all" in covered)
    for k,model in enumerate(MODELS):
        _,base,mu,ll,run = draws(updates if model in covered else jobs,model)
        use = np.isfinite(base[:,1])
        r = mu[use,:n]@basis.T - basis@t["yG"]
        extra = base[use,1]+ll[use,1]-ll[use,0]
        for name,op in ops.items():
            z = r@op.bin_operator.T
            b = -.5*np.einsum("ij,ij->i",z,z)
            if name=="base":
                np.testing.assert_allclose(b,ll[use,0],rtol=0.,atol=1.e-7)
            w = softmax(b+extra)
            sd = np.sqrt(op.cov.diagonal())
            residual = (r[:,nb:]-r[:,:nb]@op.gain.T)/sd
            tails = (w@ndtr(residual)).reshape(-1,3)
            ess,peak = 1./(w@w),w.max()
            if model=="all":
                controls[name] = 2.*np.minimum(tails,1.-tails),ess,peak
                continue
            ctrl,e,p = controls[name]
            values = (tails[k-1,0],*ctrl[k-1,1:])
            if name=="base" and not updates:
                ref = [float(original[model][key]) for key in ("null_tail","p_minus8","p_plus8")]
                np.testing.assert_allclose(values,ref,rtol=1.e-7,atol=0.)
            terms = w*ndtr(residual[:,3*(k-1)])
            runs = [terms[run[use]==j].sum()/w[run[use]==j].sum() for j in (0,1)]
            terms /= terms.sum()
            rows.append((name,model,*values,sd[3*(k-1)],min(ess,e),max(peak,p),
                         1./(terms@terms),terms.max(),*runs))
    table(Path(os.environ["W39_JOB"]),"tails.csv",
          "variant gas null_tail p_minus8 p_plus8 conditional_sigma min_ess_B peak_B "
          "tail_ess tail_peak tail_1 tail_2",rows)


if __name__=="__main__":
    evaluate(*sys.argv[1:])
