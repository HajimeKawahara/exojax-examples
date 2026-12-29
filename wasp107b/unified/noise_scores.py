"""Evaluate the common planet with Gaussian calibration instead of free continua."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.linalg import block_diag
from exojax.utils.information import orthramp

from criteria import rate
from diagnose import profile, joint_check
from family import observation
from camera_terms import SCALES
from passbands import U, VISITS, DEGREE, arrays, continuum
from solve import best


def calibration(obs,sol,rule):
    # Conditional coefficient means at the fitted planet and stellar fractions.
    result = {}
    for k,v in obs.obs.items():
        residual = v.data-v.observe(sol.y[obs.ix[k]])
        if k=="G395H":
            modes = 150.*v.d[:,None]
        else:
            w = arrays()[-1][k][0].mean(0)
            x = continuum(w,DEGREE[k])[v.mask]
            width = {"Bare":0.,"ShortBare":0.,"Narrow":150.}.get(rule,300.)
            modes = x*width
            if k=="MIRI" and rule in ("Edge","Mix","Red",*SCALES,
                                       "MIRIHalf","MIRIShort","MIRILarge","CameraTransfer",
                                       "MIRIFloor","MIRITail","MIRIBand","MIRIFlat"):
                modes = np.column_stack((modes,1000.*np.maximum(v.wave-10.5,0.)/1.5))
        coeff = modes.T@v.solve(residual)
        correction = modes@coeff
        total = v.logp(sol.y[obs.ix[k]])
        result[k] = dict(logp=total,logdet=v.logdet,amplitudes_sd=coeff.tolist(),
                         correction=correction.tolist(),raw_rms=np.mean(residual**2)**.5,
                         peak=np.max(abs(correction)))
    return result


def windows(obs,z,u,combine=False):
    # Repeat joint_check using top hats in physical depth units. Add an
    # alternating triple, motivated by the residual around 7.32 microns.
    n = len(z)
    start = obs.rows["F322W2"][0]
    patterns,labels = [],[]
    for key in VISITS[1:]:
        rows = obs.rows[key]
        for width in (1,2,3,4,6,8,-3):
            for g in np.lib.stride_tricks.sliding_window_view(rows,abs(width)):
                x = np.zeros(n-start)
                x[g-start] = 1. if width>0 else [-.5,1.,-.5]
                patterns.append(x)
                labels.append((key,width,*obs.wave[g[[0,-1]]]))
    chol = block_diag(*(obs.obs[k].L for k in VISITS[1:]),np.eye(2))
    cases = np.linalg.solve(chol,np.stack(patterns,axis=1))
    a = np.pad(cases,((start,0),(0,0)))
    r = orthramp(z,u,a,np.ones(len(z)))
    score = np.asarray(r["z"])
    np.testing.assert_allclose(score,(a.T@(z-u@(u.T@z)))/np.sqrt(r["q"]),atol=1.e-7)
    # As for joint_check, simulate the refitted external residuals.
    root = np.linalg.cholesky(np.eye(n-start)-u[start:]@u[start:].T+1.e-12*np.eye(n-start))
    templates = cases.T@root/np.sqrt(np.asarray(r["q"]))[:,None]
    np.testing.assert_allclose(np.linalg.norm(templates,axis=1),1.,atol=1.e-5)
    rng = np.random.default_rng(45213)
    index = [np.flatnonzero([q[0]==k for q in labels]) for k in VISITS[1:]]
    def maxima(t):
        return np.stack([abs(t[g]).max(0) for g in index])
    peak = np.hstack([maxima(templates@rng.normal(size=(n-start,1000))) for _ in range(50)])
    maximum = peak.max(0)
    output = {}
    for k in VISITS[1:]:
        i = max((j for j,q in enumerate(labels) if q[0]==k),key=lambda j:abs(score[j]))
        output[k] = dict(test=labels[i],z=score[i],p=rate(maximum>=abs(score[i])))
    result = dict(tested=len(score),q95=np.quantile(maximum,.95),peak=output)
    if combine:
        joint = np.sum(maxima(score)**2)
        null = np.sum(peak**2,axis=0)
        result.update(joint=joint,tail=rate(null>=joint),joint95=np.quantile(null,.95))
    return result

def run(*cases):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    result = {}
    dest = Path(os.environ["MCEG_RESULT"])
    for case in cases:
        job,audit,view,tag = case.split("/")
        key = view+tag
        check = json.loads((U/audit/"checks.json").read_text())[key]
        obs = observation(view)
        d,table,row = profile(job,key,obs)
        label,z,u,_,_ = joint_check.basis(d,table,key)
        assert label==check["label"] and all(not x.shape[1] for x in obs.design.values())
        cal = calibration(obs,best(job,key),view[5:].split("-")[0])
        cost = row["cost"]+sum(q["logdet"] for q in cal.values())
        per = {k:sum(v["logp"] for name,v in check["delete"].items() if name.startswith(k+":"))
               for k in ("NRS1","NRS2",*VISITS[1:])}
        scan = windows(obs,z,u)
        out = dict(channels=len(obs.data),normalized=cost,calibration=cal,scan=scan,
                   block_total=sum(per.values()),block_logp=per)
        print(key,round(cost,2),round(sum(per.values()),2),min(q["p"]["estimate"] for q in scan["peak"].values()),flush=True)
        result[case] = out
        dest.with_name("scores.json").write_text(json.dumps(result))
    dest.write_text(json.dumps(dict(summary="Normalized fit, 60 block predictions, conditional calibration and external raw window scans at one fitted planet. Compare like observations only.")))


if __name__=="__main__":
    run(*sys.argv[1:])
