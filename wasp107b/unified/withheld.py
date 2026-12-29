"""Compare deleted-region predictions after a full nonlinear refit on retained rows."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import chi2

import joint_check
import retrieval
from carbon import Sulfur
from diagnose import deleted_blocks, profile
from model import START, SCALE
from passbands import WINDOWS
from solve import best, STEP
from family import observation, hypothesis

retrieval.SCALE = STEP


def blocks(obs,train,view):
    parts = []
    for k,rows in obs.rows.items():
        a,b = obs.obs[k],train.obs[k]
        assert np.all(a.mask | ~b.mask)
        ix = rows[~b.mask[a.mask]]
        if len(ix):
            parts.append((k,ix))
    if len(parts)>1:
        yield "joint",np.concatenate([ix for k,ix in parts])
    for k,ix in parts:
        yield k,ix
        if view.endswith(("previous","priorfull")) and len(WINDOWS[k])>1:
            for a,b in WINDOWS[k]:
                yield f"{k}@{a}",ix[(obs.wave[ix]>=a)&(obs.wave[ix]<=b)]


def measure(obs,labels,tests):
    rows = {}
    for (k,ix),pred in zip(labels,tests,strict=True):
        w = np.linalg.solve(pred.covariance,np.ones(len(ix)))
        err = pred.error
        rows[k] = dict(n=len(ix),lo=obs.wave[ix].min(),hi=obs.wave[ix].max(),q=pred.chi2,
            logp=pred.logpdf,mean=w@err/w.sum(),sd=w.sum()**-.5,z=w@err/np.sqrt(w.sum()),
            tail=chi2.sf(pred.chi2,len(ix)),residual=err.tolist(),
            marginal_sd=np.sqrt(pred.covariance.diagonal()).tolist())
    return rows


def score(job,view,tag,engine,tables,obs,chol):
    key = view+tag
    sol = best(job,key)
    train = observation(view)
    labels = list(blocks(obs,train,view))
    indices = [i for k,i in labels]
    data,table,row = profile(job,key,obs)
    t = int(sol.p[1])
    hyp,layers = hypothesis(engine,tag,3400)
    fn = hyp.forward(engine,tables,t,layers)
    np.testing.assert_allclose(fn(sol.p),sol.y,rtol=0.,atol=1.e-5)
    def residual(p):
        return np.r_[obs.residual(fn(p)),(p[10:12]-START[10:12])/SCALE[10:12],0.]
    table[f"{key}_{t}_jac"] = retrieval.jacobian(residual,sol.p,sol.free)
    _,z,u,_,_ = joint_check.basis(data,table,key)
    # A common flat prior on visit continua. First hold the remaining
    # parameters fixed at their training values, then propagate the local
    # atmospheric and stellar directions evaluated at that training fit.
    design = block_diag(*obs.design.values(),np.zeros((2,0)))
    fixed = measure(obs,labels,deleted_blocks(chol@z,design,chol,indices))
    reference = z@z-sol.cost
    np.testing.assert_allclose(next(iter(fixed.values()))["q"],reference,atol=1.e-5,rtol=0.)
    local = measure(obs,labels,deleted_blocks(chol@z,chol@u,chol,indices))
    print(key,t,sol.p[22],round(reference,3),round(next(iter(local.values()))["q"],3),flush=True)
    return dict(temperature=t,log_vmr=sol.p[22],train_cost=float(sol.cost),fixed=fixed,local=local)


def run(*cases):
    out = Path(os.environ["MCEG_RESULT"])
    engine = Sulfur()
    views = [a.split("/")[1] for a in cases]
    base = {v.split("-")[0]+"-full" if v.endswith(("-silicate","-priorfull","-fourfull","-sixfull")) else
            v.split("-")[0] if v.startswith("noise") else "poly" for v in views}
    assert len(base)==1
    obs = observation(base.pop())
    chol = block_diag(*(v.L for v in obs.obs.values()),np.eye(2))
    order = []
    for case in cases:
        job,view,*tags = case.split("/")
        for tag in tags or ("plain","CS2"):
            order.append((int(best(job,view+tag).p[1]),job,view,tag))
    result,now = {},None
    for t,job,view,tag in sorted(order):
        if now!=t:
            tables = None
            tables = engine.load(t)
            now = t
        result[view+tag] = score(job,view,tag,engine,tables,obs,chol)
        out.with_name("predictions.json").write_text(json.dumps(result))
    out.write_text(json.dumps(dict(summary="Nonlinear omission fits. Local propagation and fixed-at-training predictions on previously spent data.")))


if __name__=="__main__":
    run(*sys.argv[1:])
