"""Compare noise models on the admitted averages with out-of-block log scores."""
import json
import os
from pathlib import Path

import jax
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from blocks import splits
from checks import diagnostic
from grid import ROOT
from model import START, SCALE
from observations import Observation, inputs, means, total
from retrieval import Fit


def predictive(g, obs, ref, derivative):
    # The projected precision gives exact deleted-block predictions in the
    # linear Gaussian model, including the guard observations in the deletion.
    j = obs.observe(derivative)
    v = j[:,10:12]*SCALE[10:12]
    r = obs.data-obs.observe(ref.y)-j[:,10:12]@(START[10:12]-ref.p[10:12])
    l = cho_factor(obs.cov + v @ v.T)
    inv = cho_solve(l,np.eye(len(r)))
    x = j[:,:10]
    px = inv @ x
    p = inv - px @ np.linalg.solve(x.T@px,px.T)
    result = []
    for _,train,test,block in splits(g,obs):
        sel = ~train
        left = np.flatnonzero(test[sel])
        var = cho_solve(cho_factor(p[np.ix_(sel,sel)]),np.eye(sel.sum()))
        error = (var @ (p @ r)[sel])[left]
        for idx in np.unique(block):
            rows = block==idx
            cov = var[np.ix_(left[rows],left[rows])]
            logp = Observation(error[rows],cov,obs.wave[test][rows]).logp(np.zeros(rows.sum()))
            result.append(logp)
    return np.array(result)


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    data = dict(np.load(ROOT/"stress/fits.npz"))
    ref = Fit.read(data,"base")
    jac = np.load(ROOT/"responses/jacobian.npz")["uniform_jac"]
    spectra = dict(np.load(ROOT/"means/fits.npz"))
    candidates = {name[:-2]:y-ref.y for name,y in spectra.items()
                  if name.endswith("_y") and not name.startswith(("mix","start","uniform"))}
    candidates.update({name[:-7]:v for name,v in data.items() if name.endswith("_change")})
    for key in ("spot","gradient","partial"):
        candidates[key] = data[key+"_y"]-ref.y
    report,metrics = {},{}
    for name in ("base","formal","broad","correlated","ld","diagonal","narrow"):
        obs = means(g,total(g,name))
        sol = Fit.read(data,name)
        scores = predictive(g,obs,ref,jac)
        if name=="base":
            first = scores
        se = float(np.std(scores-first,ddof=1)*np.sqrt(len(scores)))
        report[name] = item = dict(chi=sol.cost,logp=float(obs.logp(sol.y)-.5*sol.penalty),
                                 cv_delta=float(sum(scores-first)),cv_se=se)
        ld = np.round(obs.observe(g["block"]+5*g["d"])).astype(int)
        if name in ("base","broad","formal","correlated"):
            check = diagnostic(obs,sol,candidates,ld,seed=10728)
            item["checks"] = check
            item["pass"] = check["joint"]["ok"] and all(
                row["deviance"]["ok"] and row["coverage90"]["ok"] for row in check["detectors"].values())
        print(name,"chi",round(sol.cost,2),"logp",round(item["logp"],2),
              "block change",round(item["cv_delta"],2),round(se,2),item.get("pass"),flush=True)
        metrics[name] = dict(value=item["cv_delta"],unit="nat")
    dest.with_name("scatter.json").write_text(json.dumps(report,indent=2))
    dest.write_text(json.dumps(dict(summary="Compressed calibration sensitivity evaluated. Carry credible noise alternatives into forecasts.",
                                    metrics=metrics)))


if __name__=="__main__":
    run()
