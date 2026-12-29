"""Cross-check the conditional line scores and calibrate the template scans."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from orthramp import factorize
from scipy.linalg import solve_triangular
from scipy.stats import norm

from criteria import rate
from detail import conditional
from passbands import U, ROOT, arrays, layout
from subbin import shift
from trial import digest

assert digest(U/"depot/methods/uniform_amplitude/amplitude.py")=="6133c9b1579df109313f1079aa4d078daed36aee0164df2317369331f95e7d09"
from methods.uniform_amplitude.amplitude import log_average


def scan(job,obs,op):
    raw = np.load(U/job/"spectra.npz")
    ref = json.loads((U/job/"molecular.json").read_text())["matched"]["gas"]
    cal = np.load(ROOT/"calibrated/calibration.npz")
    inst = np.column_stack([cal[a][:,0]-cal[b][:,0] for a,b in
                         (("plus","minus"),("red","blue"),("wide","narrow"),("cool","hot"))])
    g,y,_,_ = arrays()
    ix = layout()[0]["G395H"]
    T = op.T
    a = T@raw["prior"][obs.mask]
    L = np.linalg.cholesky(np.eye(op.rank)+a@a.T)
    def white(x):
        return solve_triangular(L,T@x[obs.mask],lower=True)
    z = white(y-raw["predictions"][ix,0])
    nuisance = white(inst)
    signals = raw["signals"]
    gas = white(signals)
    vectors,raw_scores,expect = [],[],[]
    result = {}
    for i,name in enumerate(raw["names"]):
        other = np.column_stack((nuisance,np.delete(gas,i,axis=1)))
        fit = factorize(other,noise_std=np.ones(len(z)))
        displaced = np.column_stack([shift(g,signals[:,i],k) for k in range(-25,26)])
        d = np.array(fit.apply(white(displaced)))
        scale = np.linalg.norm(d,axis=0)
        unit = d/scale
        vectors.append(unit)
        null = unit.T@(z+gas[:,i])
        expected = unit.T@gas[:,i]
        raw_scores.append(null)
        expect.append(expected)
        np.testing.assert_allclose(null,ref[name]["scan"],rtol=1.e-5,atol=1.e-5)
        np.testing.assert_allclose(expected,ref[name]["forecast"],rtol=1.e-5,atol=1.e-5)
        ell = log_average(scale*null,scale**2,0.,2.)
        best_lag = int(ell.argmax()-25)
        result[name] = dict(score=null[25],expected=scale[25],residual=null[25]-scale[25],
                     logp=scale[25]*(null[25]-.5*scale[25]),average=ell[25],peak_lag=best_lag,
                     displaced_max=np.max(np.delete(ell,25)),power=norm.cdf(scale[25]-norm.isf(.01)),
                     amplitude_checks={u:float(log_average(scale[25]*null[25],scale[25]**2,0.,u))
                                       for u in [1.,2.,4.]})
    test = np.stack(raw_scores)-np.stack(expect)
    # Calibrate simultaneous *forecast errors* under the full local model.
    # The scan covers 51 positions per species including the exact template.
    V = np.column_stack(vectors)
    corr = V.T@V
    w,base = np.linalg.eigh(corr)
    root = base*np.sqrt(np.maximum(w,0.))
    rng = np.random.default_rng(107234)
    batch = [abs(root@rng.normal(size=(len(w),2000))).reshape(len(result),51,-1) for _ in range(50)]
    errors = np.concatenate(batch,axis=2)
    summary = {}
    for key,t,sim in (("center",test[:,25],errors[:,25]),("all",test,errors)):
        peak = abs(t).max()
        loc = np.unravel_index(np.argmax(abs(t)),t.shape)
        maxima = sim.reshape(-1,sim.shape[-1]).max(0)
        summary[key] = dict(statistic=peak,gas=raw["names"][loc[0]],
                  lag=int(loc[1])-25 if len(loc)>1 else 0,p=rate(maxima>=peak),
                  q95=np.quantile(maxima,.95))
    return dict(lines=result,simultaneous=summary)


def run(*jobs):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    records = {job:scan(job,obs,op) for job in jobs}
    out.with_name("line_scores.json").write_text(json.dumps(records))
    out.write_text(json.dumps(dict(summary="Conditional line checks using OrthRAMP, bounded amplitude and simulated maximum forecast errors. Amplitude is a shape multiplier, not an abundance.")))


if __name__=="__main__":
    run(*sys.argv[1:])
