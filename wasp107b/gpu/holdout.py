"""Assess guarded predictions against simultaneous detector envelopes with local refits."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtri

from blocks import splits
from criteria import rate
from forecast import read
from model import SCALE, START
from observations import inputs, means, Observation, total

N = 9999


def errors(g,c,rng):
    # Scale only the column errors. Keep the common calibration terms coherent.
    scores = np.load("work/noise2/scores.npz")["score"]
    weights = scores**2
    # Match the variance of a sum of weighted squares by Satterthwaite's method.
    # The factor of three reverses the Gaussian fourth moment approximately.
    dof = np.clip(3.*weights.sum(1)**2/np.sum(weights**2,axis=1),10.,1128.)
    fixed = np.column_stack([g["shared"],150.*g["d"]])
    noise = cholesky(c-fixed@fixed.T,lower=True)@rng.normal(size=(len(c),N))
    # Include finite calibration precision, using a t scale at fixed variance.
    noise *= np.sqrt((dof[:,None]-2)/rng.chisquare(dof[:,None],size=noise.shape))
    noise += fixed@rng.normal(size=(fixed.shape[1],N))
    return noise,dof


def envelope(actual,sim):
    interval = np.quantile(sim,[.005,.5,.995])
    return dict(value=float(actual),interval=interval.tolist(),ok=bool(interval[0]<=actual<=interval[2]),
                lower=rate(sim<=actual),upper=rate(sim>=actual))


def check(source,blocks,released="means",variant="correlated",support="matched"):
    out = Path(os.environ["MCEG_RESULT"])
    rng = np.random.default_rng(107302)
    g = inputs()
    c = total(g,variant)
    obs = (means(g,c) if released=="means" else
           Observation(np.load("work/gpu/"+released+"/released.npy"),c,g["wave"],
                       mask=None if support=="all" else g["use"]))
    data = read(source+"/fits.npz")
    cv = read(blocks+"/blocks.npz")
    assert np.all(cv["uniform_status"]>0)
    signal = data["all_plusCO_y" if source=="fewGases" else "uniform_y"]
    if source=="fewGases":
        np.testing.assert_array_equal(data["all_plusCO_p"],data["uniform_p"])
    j = obs.observe(data["uniform_native_jac"])*SCALE[:12]
    prior = np.eye(12)[10:]
    sim,dof = errors(g,c,rng)
    y = np.column_stack([obs.data-obs.observe(signal),obs.observe(sim)])
    del sim
    external = np.column_stack([(START[10:12]-data["uniform_p"][10:12])/SCALE[10:12],
                                rng.normal(size=(2,N))])
    z = np.zeros_like(y)
    nonlinear = np.zeros(len(z))
    visits = np.zeros(len(z),int)
    for fold,train,test,_ in splits(g,obs):
        sub = Observation(obs.data,obs.cov,obs.wave,obs.project,train)
        gain = sub.solve(obs.cov[np.ix_(train,test)]).T
        cond = obs.cov[np.ix_(test,test)]-gain@obs.cov[np.ix_(train,test)]
        gradient = j[test]-gain@j[train]
        design = np.vstack([sub.white(j[train]),prior])
        inverse = np.linalg.pinv(design,rcond=1.e-9)
        fitting = gradient@inverse
        L = cholesky(cond+fitting@fitting.T,lower=True)
        residual = y[test]-gain@y[train]-fitting@np.vstack([sub.white(y[train]),external])
        z[test] = solve_triangular(L,residual,lower=True)
        r = obs.data-obs.observe(cv["prediction"+str(fold)])
        nonlinear[test] = solve_triangular(L,r[test]-gain@r[train],lower=True)
        visits[test] += 1
    assert np.all(visits==1)
    table = {}
    for mode,vector in (("nonlinear",nonlinear),("linear",z[:,0])):
        records = dict(joint=envelope(vector@vector,np.sum(z[:,1:]**2,axis=0)))
        for name,ix in (("NRS1",~obs.d),("NRS2",obs.d)):
            samples = z[ix,1:]
            a = vector[ix]
            records[name+"_deviance"] = envelope(a@a,np.sum(samples**2,axis=0))
            records[name+"_coverage"] = envelope(np.mean(abs(a)<ndtri(.95)),np.mean(abs(samples)<ndtri(.95),axis=0))
        records["pass"] = all(row["ok"] for row in records.values())
        table[mode] = records
        print(mode,records["pass"],[(k,round(row["value"],4),row["ok"]) for k,row in records.items() if k!="pass"])
    table.update(n=N,dof=np.quantile(dof,[0.,.5,1.]).tolist(),rms_nonlinearity=float(np.std(z[:,0]-nonlinear)))
    out.with_name("validation.json").write_text(json.dumps(table,indent=2))
    out.write_text(json.dumps(dict(summary="Guarded prediction envelopes computed for both detectors with column-scale uncertainty.",
           metrics=dict(deviance=dict(value=table["nonlinear"]["joint"]["value"],unit="chi2"),
                        rms=dict(value=table["rms_nonlinearity"],unit="sigma")))))


if __name__=="__main__":
    check(*sys.argv[1:])
