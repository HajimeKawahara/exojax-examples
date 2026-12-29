"""Five-fold predictive comparisons with guarded wavelength blocks."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import eye

from grid import ROOT
from model import GASES, load, SCALE, LOW, HIGH
from observations import Observation, inputs, means, total, matched
from retrieval import fit, forward, jacobian


def splits(g, obs):
    block = np.floor((obs.wave-2.87)/.04).astype(int)
    for fold in range(5):
        test = block%5 == fold
        dist = np.min(abs(obs.wave[:,None]-obs.wave[test]),axis=1)
        train = dist>=.006
        if obs.project is not None:
            used = np.asarray(obs.project[test].sum(0)).ravel()>0
            train &= np.asarray(obs.project[:,used].sum(1)).ravel()==0.
        yield fold,train,test,block[test]


def scores(obs, fn, model, train, test, block):
    sub = Observation(obs.data,obs.cov,obs.wave,obs.project,train)
    gain = sub.solve(obs.cov[np.ix_(train,test)]).T
    conditional = obs.cov[np.ix_(test,test)]-gain@obs.cov[np.ix_(train,test)]
    residual = obs.data-obs.observe(model.y)
    r = residual[test]-gain @ residual[train]
    # Shift the temperature stencil just inside Diffgrid at an endpoint.
    # At 300 K this uses the slope from 300.00 to 300.06 K.
    p = model.p.copy()
    h = 2.e-4*SCALE[1]
    p[1] = np.clip(p[1],LOW[1]+h,HIGH[1]-h)
    j = obs.observe(jacobian(fn,p,model.free))
    assert np.isfinite(j).all()
    response = j[test]-gain @ j[train]
    # Stabilize the local predictive variance in weakly constrained directions.
    precision = model.jac.T @ model.jac + np.diag((4.*SCALE[model.free])**-2)
    predictive = conditional + response @ np.linalg.solve(precision,response.T)
    out = []
    for k in np.unique(block):
        ix = block==k
        def logp(cov):
            l = cholesky(cov[np.ix_(ix,ix)], lower=True)
            z = solve_triangular(l,r[ix],lower=True)
            return -.5*(z @ z+len(z)*np.log(2*np.pi))-np.log(l.diagonal()).sum()
        out.append([k,logp(predictive),logp(conditional)])
    return np.array(out)


def run(training,released=None,variant="base",support="all"):
    dest = Path(os.environ["MCEG_RESULT"])
    ref = dict(np.load(ROOT/training/"fits.npz"))
    g = inputs()
    c = total(g,variant)
    bins,cols = matched(g,.99 if support=="strict" else 0.)
    obs = (means(g,c,bins) if released in (None,"means") else
           Observation(np.load(ROOT/released/"released.npy"),c,g["wave"],eye(len(c),format="csr"),
                       mask=None if support=="all" else cols))
    if training.startswith("iso"):
        from isotopes import load_iso
        _,_,_,predict = load_iso()
    else:
        _,_,_,predict = load()
    engine = jax.jit(predict)
    values,metrics = {},{}
    for key in ["uniform",*["no"+k for k in GASES],"clear"]:
        fn = forward(engine,ref[key+"_f"])
        rows = []
        status = []
        for fold,train,test,block in splits(g,obs):
            part = Observation(obs.data,obs.cov,obs.wave,obs.project,train)
            result = fit(part,fn,ref[key+"_p"],ref[key+"_free"],name=f"{key}_{fold}")
            if result.status==0:
                result = fit(part,fn,result.p,result.free,name=f"{key}_{fold}_retry")
            if result.p[1]<301. or result.p[1]>999.:
                start = ref[key+"_p"].copy()
                start[result.free] = ref["uniform_p"][result.free]
                alt = fit(part,fn,start,result.free,name=f"{key}_{fold}_alternate")
                if alt.cost<result.cost:
                    result = alt
            status.append(result.status)
            rows.append(scores(obs,fn,result,train,test,block))
            values[f"{key}_fold{fold}"] = result.p
            if key=="uniform":
                values["prediction"+str(fold)] = result.y
        values[key] = np.vstack(rows)
        values[key+"_status"] = status
        delta = values["uniform"][:,1:]-values[key][:,1:]
        se = delta.std(0,ddof=1)*np.sqrt(len(delta))
        print(key,"paired gain",delta.sum(0),"SE",se,flush=True)
        metrics[key] = dict(value=float(delta[:,0].sum()),unit="nat")
        metrics[key+"_SE"] = dict(value=float(se[0]),unit="nat")
        np.savez(dest.with_name("blocks.npz"),**values)
    with np.load(dest.with_name("blocks.npz")) as stored:
        for key,record in metrics.items():
            name = key.removesuffix("_SE")
            np.testing.assert_array_equal(stored[name][:,0],stored["uniform"][:,0])
            delta = stored["uniform"][:,1]-stored[name][:,1]
            expected = delta.std(ddof=1)*np.sqrt(len(delta)) if key.endswith("_SE") else delta.sum()
            np.testing.assert_allclose(expected,record["value"],atol=1.e-9)
    dest.write_text(json.dumps(dict(summary="Guarded predictive refits finished. Evaluate block concentration and null calibration.",
                                    metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
