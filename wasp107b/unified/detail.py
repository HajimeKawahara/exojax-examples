"""Separate information in the means from the remaining native contrasts."""
import json
import os
from pathlib import Path
import sys
import numpy as np

from passbands import U, Sample, arrays, layout
from trial import digest

assert digest(U/"depot/methods/conditional_spectra/conditional.py")=="03f3120f7adb36d19d1bd6ebf9fd8444d1d0ded6585881325479b4319f72829c"
sys.path.insert(0,str(U/"depot"))
from methods.conditional_spectra.conditional import Conditional


def conditional():
    g,_,_,_ = arrays()
    obs = Sample(subset=("G395H",)).obs["G395H"]
    a = Conditional(obs.cov,g["b"][:,g["use"]])
    assert (a.bin_rank,a.rank)==(528,2479)
    np.testing.assert_allclose(a.bins@obs.data,g["u"],atol=1.e-7,rtol=0.)
    return obs,a


def slope(obs,op):
    from leakage import rows,operators
    archive = dict(np.load(U/"uLeak/weights.npz"))
    r = rows("G395H")[1][obs.mask]
    result = {}
    for k in ("F322W2","F444W"):
        y,c,x,matrix,left,right = operators(k,"native")
        key = k+"native"
        for radius in (250,1000):
            tag = key+"_"+str(radius)
            h = archive[tag]
            g = np.zeros(len(obs.data))
            g[right] = h[len(left):]
            low = op.bins.T@(op.gain.T@g)
            extra = g-low
            c0 = obs.cov
            sd = np.sqrt(extra@c0@extra)
            np.testing.assert_allclose(op.bins@c0@extra,0.,atol=2.e-7)
            raw = extra@obs.data
            full = matrix.T@h
            projected = full-r.T@extra
            n = matrix.indices.max()-matrix.indices.min()+1
            record = dict(slope=h@y,sd=np.sqrt(h@c@h),extra=raw,extra_sd=sd,
                 fraction=sd**2/(h@c@h),removed=r.T@extra@np.ones(r.shape[1]),
                 inflation_full=radius*np.sqrt(n)*np.linalg.norm(full))
            # The covariance can couple remote rows. Use the union of both
            # supports for the same RMS test on the projected estimator.
            support = np.flatnonzero((projected!=0.)|(full!=0.))
            scale = radius*np.sqrt(len(support))
            record.update(same_support=len(support),bias=scale*np.linalg.norm(full),
                          bias_without_extra=scale*np.linalg.norm(projected),
                          box=radius*np.abs(full).sum(),box_without_extra=radius*np.abs(projected).sum())
            result[tag] = record
    return result


def run(*solutions):
    dest = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    data = obs.data
    model = {}
    for s in solutions:
        job,family = s.split("/")
        with np.load(U/job/"fits.npz") as f:
            model[s] = obs.observe(f[str(f[family+"_best"])+"_y"][layout()[0]["G395H"]])
    # Fixed predictions. Distances and changes in log likelihood at these
    # parameter values differ from optimization or marginal evidence.
    names = list(model)
    matrix = np.column_stack(list(model.values()))
    summary = {}
    for label,operator in [("means",op.bin_operator),("extra",op.T)]:
        residual = operator@(data[:,None]-matrix)
        q = (residual**2).sum(0)
        distance = np.sum((residual[:,:,None]-residual[:,None,:])**2,axis=0)
        summary[label] = dict(q=q.tolist(),distance=distance.tolist(),
                              dlogp=(.5*(q[None,:]-q[:,None])).tolist())
    np.testing.assert_allclose(np.add(summary["means"]["q"],summary["extra"]["q"]),
                               (obs.white(data[:,None]-matrix)**2).sum(0),atol=1.e-6,rtol=0.)
    report = dict(names=names,**summary)
    if len(names)<=6:
        report["slope"] = slope(obs,op)
    dest.with_name("partition.json").write_text(json.dumps(report))
    dest.write_text(json.dumps(dict(summary="Matched sampling with the exact binning operator and conditional native contrasts. Fixed spectra only.",
                  metrics=dict(extra=dict(value=op.rank,unit="contrasts")))))


if __name__=="__main__":
    run(*sys.argv[1:])
