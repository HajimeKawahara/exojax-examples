"""Position check for the F444W and MIRI levels at their two selected widths."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import combine_pvalues, norm

from criteria import rate
from diagnose import deleted_blocks, joint_check, observation, profile
from detail import Conditional
from band_shape import BANDS, SHIFT


def scan(job,view,tag,local,count):
    job,_,grid = job.partition(":")
    obs = observation(view)
    d,t,s = profile(job,view+tag,obs)
    key,z,u,_,_ = joint_check.basis(d,t,view+tag)
    np.testing.assert_allclose(z@z,s["cost"],atol=1.e-5)
    if grid:
        folder = Path("work/unified")/grid
        name = job+"/"+key
        with np.load(folder/"forecasts.npz") as f:
            z[:-2] = d.residual(f[name])
        change = json.loads((folder/"errors.json").read_text())[name]["delta_q"]
        np.testing.assert_allclose(z@z,s["cost"]+change,atol=1.e-5,rtol=0.)
    if not local:
        u = u[:,:0]
    groups,known,where = [],[],[]
    for k,(lo,hi) in BANDS.items():
        v = obs.obs[k]
        cut = (lo<=v.wave)&(v.wave<=hi)
        n = cut.sum()
        assert v.mask.all() and n==(20 if k=="F444W" else 3)
        bins = np.lib.stride_tricks.sliding_window_view(np.arange(len(cut)),n)
        start = np.where(cut)[0][0]
        normed = v.white(np.eye(len(cut)))
        c = normed.T@normed
        h = c[bins[:,:,None],bins[:,None,:]].sum(2)
        h /= np.sqrt(h.sum(1,keepdims=True))
        op = Conditional(v.cov,np.eye(len(cut))[~cut],cut)
        a = op.T@cut
        np.testing.assert_allclose(h[start],(op.T.T@(a/np.linalg.norm(a)))[cut],
                                   rtol=1.e-8,atol=1.e-10)
        known.append(h)
        groups.append(obs.rows[k][bins])
        where.append(start)
    i,j = np.indices(tuple(map(len,groups))).reshape(2,-1)
    original, = np.flatnonzero((i==where[0])&(j==where[1]))
    rows = np.hstack([groups[0][i],groups[1][j]])
    second = []
    for k,(lo,hi) in SHIFT.items():
        ix = obs.rows[k]
        second.extend(ix[(obs.wave[ix]>=lo)&(obs.wave[ix]<=hi)])
    moved, = np.flatnonzero((rows==second).all(axis=1))
    levels = np.zeros((len(rows),2,23))
    levels[:,0,:20],levels[:,1,20:] = known[0][i],known[1][j]
    chol = block_diag(*(o.L for o in obs.obs.values()),np.eye(2))
    held = deleted_blocks(chol@z,chol@u,chol,rows)
    errors = np.stack([p.error for p in held])
    cov = np.stack([p.covariance for p in held])
    # Use one projected realization across all overlapping intervals.
    target,ix = np.unique(rows,return_inverse=True)
    ix = ix.reshape(rows.shape)
    op = block_diag(*(obs.obs[k].white(np.eye(len(obs.rows[k]))) for k in BANDS))
    np.testing.assert_array_equal(target,np.concatenate([obs.rows[k] for k in BANDS]))
    precision = op.T@(op-u[target]@(u[target].T@op))
    score = op.T@(z-u@(u.T@z))[target]
    np.testing.assert_allclose(np.einsum("ijk,ik->ij",cov,score[ix]),errors,
                               rtol=1.e-7,atol=1.e-5)
    np.testing.assert_allclose(cov@precision[ix[:,:,None],ix[:,None,:]],
                               np.broadcast_to(np.eye(23),cov.shape),atol=1.e-7)
    metric = levels@cov@levels.transpose(0,2,1)
    weights = []
    for order in ([0,1],[1,0]):
        L = np.linalg.cholesky(metric[:,order,:][:,:,order])
        effect = np.linalg.solve(L,levels[:,order,:]@cov)
        signs = np.array([1.,-1.])[order]/np.sqrt(2.)
        contrast = np.einsum("j,ijk->ik",signs,effect)
        v = np.zeros((len(rows),len(score)))
        np.put_along_axis(v,ix,contrast,axis=1)
        a,b = np.linalg.solve(L[original],(levels[original]@errors[original])[order])[order]
        check = combine_pvalues([norm.sf(a),norm.cdf(b)],method="stouffer").statistic
        np.testing.assert_allclose(check,v[original]@score,atol=1.e-7)
        weights.append(v)
    weights = np.stack(weights)
    values = weights@score
    def result(p):
        return dict(z=values[:,p].tolist(),ranges=obs.wave[rows[p,[0,19,20,22]]].tolist())
    peak = np.abs(values).max(0).argmax()
    threshold = abs(values[:,original]).max()
    high = abs(values[:,peak]).max()
    lam,V = np.linalg.eigh(precision)
    root = V*np.sqrt(lam.clip(min=0.))
    w = (weights@root).reshape(-1,len(score))
    np.testing.assert_allclose((w*w).sum(1),1.,atol=1.e-7)
    rng = np.random.default_rng(230109)
    maxima,fixed,shifted = [],[],[]
    assert count%500==0
    for _ in range(count//500):
        draws = abs(rng.standard_normal((500,len(score)))@w.T)
        fixed.append(draws[:,[original,original+len(rows)]].max(1))
        shifted.append(draws[:,[moved,moved+len(rows)]].max(1))
        maxima.append(draws.max(1))
    fixed,maxima = np.concatenate(fixed),np.concatenate(maxima)
    shift = abs(values[:,moved]).max()
    return dict(shifted=result(moved),shift_fixed=rate(np.concatenate(shifted)>=shift),
                shift_anywhere=rate(maxima>=shift),fit=key,original=result(original),maximum=result(peak),positions=len(rows),
                fixed=rate(fixed>=threshold),anywhere=rate(maxima>=threshold),
                peak=rate(maxima>=high),critical95=np.quantile(maxima,.95))


def run(count,*items):
    dest = Path(os.environ["MCEG_RESULT"])
    results = {}
    for case in items:
        for mode in ("fixed","local"):
            r = scan(*case.split("/"),mode=="local",int(count))
            results[case+"/"+mode] = r
            print(case,mode,r["original"]["z"],r["anywhere"]["estimate"],r["peak"]["estimate"],flush=True)
        dest.with_name("levels.json").write_text(json.dumps(results,allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Search all placements of the fixed F444W and MIRI window widths. Conditional fixed and local cross-check of the level discrepancy.")))


if __name__=="__main__":
    run(*sys.argv[1:])
