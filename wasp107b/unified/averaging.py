"""Propagate instrument-specific error choices into the gas comparison."""
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from band_forecast import visit, archived, estimate, summarize
from errors import selected
from marginal import LABELS
from passbands import VISITS, U

RULES = ["Quoted","Edge","Transfer"]
PRIOR = {"equal":[1/3]*3,"tight":[.8,.1,.1]}
FIXED = dict(Mix=[2,1,1,1],Red=[2,2,2,1])
BANDS = VISITS[1:]


def columns(y,wide,verify):
    ref = "-full" if wide else ""
    laws = RULES+(list(FIXED) if verify else [])
    out = {}
    for k in BANDS:
        block = []
        for law in laws:
            obs = selected(law+(ref if k=="MIRI" else ""))
            v = obs.obs[k]
            ll = visit(y,obs.ix[k],v)[0]
            block.append(np.c_[ll,np.full(len(ll),v.logdet/2)])
        out[k] = np.stack(block,axis=1)
    d = np.stack(list(out.values()),axis=1)
    if verify:
        for j,mode in enumerate(FIXED.values(),3):
            np.testing.assert_allclose(d[:,:,j],d[:,np.arange(4),mode],atol=1.e-8,rtol=0.)
    return d[:,:,:3]-d[:,:,1:2]


def choices(ll):
    for name,idx in FIXED.items():
        yield name,ll[:,np.arange(4),idx].sum(1),None
    for name,p in PRIOR.items():
        x = ll+np.log(p)
        marginal = logsumexp(x,axis=2,keepdims=True)
        weight = np.exp(x-marginal)
        total = marginal.sum(1)[:,0]
        test = x[:32]
        exact = np.stack([test[:,np.arange(4),idx].sum(1)
                          for idx in product(range(3),repeat=4)])
        np.testing.assert_allclose(total[:32],logsumexp(exact,axis=0),atol=1.e-8,rtol=0.)
        np.testing.assert_allclose(weight.sum(2),1.,atol=1.e-9)
        yield name,total,weight


def evaluate(src):
    verify = src=="check"
    if verify:
        a = archived()
        pi = np.ones(len(a["p"]))
        z = np.zeros(len(LABELS))
        model = "fixture"
    else:
        r = json.loads((U/src/"reference.json").read_text())
        assert r["labels"]==LABELS
        model,z = r["model"],np.array(r["log_z"])
        a = dict(np.load(U/src/"draws.npz"))
        pi = a["pi"][a["take"]]
    data,errors = {},[]
    for wide in (False,True):
        keys = ["full"] if wide else ["native","means","sing"]
        ref = [LABELS.index("Edge-"+x) for x in keys]
        raw = columns(a["y"],wide,verify)
        for i,law in enumerate(RULES):
            if wide and i==0:
                continue
            ids = [LABELS.index(law+"-"+x) for x in keys]
            diff = a["ll"][:,ids]-a["ll"][:,ref]
            errors.append(np.max(abs(diff-raw[:,:,i,0].sum(1)[:,None])))
        assert max(errors)<1.e-6
        # Retain the Edge common constant separately for each data support.
        for name,delta,prob in choices(raw[:,:,:,0]-raw[:,:,:,1]):
            masses = a["lw"][:,ref]+z[ref]+delta[:,None]
            _,cov = estimate(masses+np.log(pi)[:,None],pi)
            q = summarize(masses)
            for j,k in enumerate(keys):
                w = np.exp(q.log_weights[:,j])
                t = dict(log_z=q.log_z[j],ess=q.ess[j],peak=q.peak[j],
                         sd=np.sqrt(cov[j,j]),temperature=w@a["p"][:,1],
                         methane_above_1=w@(a["p"][:,6]>=-6.),
                         cs2_above_point1=w@(a["p"][:,22]>-7.))
                if prob is not None:
                    t["probability"] = dict(zip(BANDS,np.einsum("i,ijk->jk",w,prob).tolist()))
                data[name+"-"+k] = t
    print(src,model,"largest discrepancy",max(errors),flush=True)
    return dict(model=model,results=data,reference_error=max(errors))


def run(*sources):
    dest = Path(os.environ["MCEG_RESULT"])
    checks = {src:evaluate(src) for src in sources}
    record = dict(rules=RULES,priors=PRIOR,assignment=FIXED,entries=checks)
    dest.with_name("estimates.json").write_text(json.dumps(record))
    dest.write_text(json.dumps(dict(summary="Instrument-specific noise laws on identical atmospheric samples. Compare normalizations only on the same rows. Inspect each run before combining.")))


if __name__=="__main__":
    run(*sys.argv[1:])
