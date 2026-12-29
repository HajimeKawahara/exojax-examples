"""Is the selected G395H interval unusual among windows of the same width?"""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import chi2

from criteria import rate
from detail import Conditional
from diagnose import deleted_blocks, joint_check, profile
from family import observation
from observations import total
from passbands import arrays,U
from solve import best
from trial import digest

assert digest(U/"depot/methods/block_moments/blocks.py")=="6d24ea3a21c2b7398eec17e7a76d62ff3a952855074c91632f5677819b2d6fe2"
from methods.block_moments.blocks import block_moments

WIDTHS = [1,3,6,13,26,52,105,210,420]


def scan(v,z,u,ix,bins=None):
    rng = np.random.default_rng(244102)
    n = len(v.data)
    def maxima(a):
        # Contiguous positions in each detector after applying the mask.
        val,where = [],[]
        end = int(np.sum(~v.d))
        assert v.d[end:].all() and not v.d[:end].any()
        for k in WIDTHS:
            q = a[k:]-a[:-k]
            q[end-k+1:end] = -np.inf
            val.append(q.max(0))
            if q.shape[1]==1:
                where.append(int(q[:,0].argmax()))
        return np.array(val),where
    def sums(a):
        return np.pad(np.cumsum(a[:n]**2,axis=0),((1,0),(0,0)))
    def project(x):
        y = x[:n]
        return y if bins is None else y-bins.T@(bins@y)
    y = project(z)
    data,where = maxima(sums(y[:,None]))
    maxima_mc,target_mc = [],[]
    for _ in range(80):
        x = rng.normal(size=(len(z),250))
        mock = project(x-u@(u.T@x))
        maxima_mc.append(maxima(sums(mock))[0])
        target_mc.extend((mock[ix]**2).sum(0))
    null = np.hstack(maxima_mc)
    peak = {}
    for j,k in enumerate(WIDTHS):
        a = where[j]
        p = rate(null[j]>=data[j,0])
        peak[k] = dict(lo=v.wave[a],hi=v.wave[a+k-1],q=data[j,0],
                     tail=p,adjusted=min(1.,len(WIDTHS)*p["estimate"]))
    a = project(u)[ix]
    c = np.eye(len(ix))-a@a.T
    if bins is not None:
        c -= bins[:,ix].T@bins[:,ix]
    q,m,cov = block_moments(y[ix],c,[len(ix)],[1,2,4,8])
    np.testing.assert_allclose(q[0],y[ix]@y[ix])
    return dict(peaks=peak,point=rate(np.array(target_mc)>=q[0]),total=y@y,observed=q.tolist(),expected=m.tolist(),
                sd=np.sqrt(cov.diagonal()).tolist(),target=rate(null[-1]>=q[0]))


def partition(pred,bins):
    c = pred.covariance
    s = np.sqrt(np.diag(c))
    skew = np.max(abs(c-c.T)/np.outer(s,s))
    assert skew<1.e-12
    op = Conditional((c+c.T)*.5,bins)
    y = pred.error
    values = []
    for t in (op.bin_operator,op.T):
        q = np.sum((t@y)**2)
        values.append(dict(q=q,n=len(t),tail=chi2.sf(q,len(t))))
    np.testing.assert_allclose(values[0]["q"]+values[1]["q"],pred.chi2,rtol=1.e-9)
    return dict(skew=skew,retained=values[0],extra=values[1],logp=pred.logpdf,q=pred.chi2)


def run(*rules):
    out = Path(os.environ["MCEG_RESULT"])
    result = {}
    g = arrays()[0]
    for rule in rules:
        extra = rule.startswith("extra")
        rule = rule.removeprefix("extra")
        name,_,methane = rule.partition("/")
        view = "noise"+name
        tag = methane or "CS2+loss285+limited"
        obs = observation(view)
        d,table,_ = profile("uWeakRetry+uTangent" if methane else "uNoise",view+tag,obs)
        _,z,u,_,_ = joint_check.basis(d,table,view+tag)
        v = obs.obs["G395H"]
        def select(k):
            r = obs.rows[k]
            return r[(obs.wave[r]>=4.52)&(obs.wave[r]<=4.82)]
        ix,r = map(select,["G395H","F444W"])
        assert len(ix)==420 and len(r)==20
        b = g["b"][:,v.mask][:,ix]
        b = b[np.any(b!=0.,axis=1)]
        if extra:
            op = Conditional(v.cov,g["b"][:,v.mask])
            if methane:
                assert (op.bin_rank,op.rank)==(528,2492)
            bins = op.bin_operator@v.L
            np.testing.assert_allclose(bins@bins.T,np.eye(len(bins)),atol=1.e-10)
            report = scan(v,z,u,ix,bins)
            contrast = op.T@(v.L@z[:len(v.data)])
            np.testing.assert_allclose(report["total"],contrast@contrast,atol=1.e-6,rtol=0.)
            result[rule] = report
            print(rule,"Extra",report["observed"][0],report["target"],flush=True)
            out.with_name("scatter.json").write_text(json.dumps(result))
            continue
        report = scan(v,z,u,ix)
        chol = block_diag(*(a.L for a in obs.obs.values()),np.eye(2))
        pred = deleted_blocks(chol@z,chol@u,chol,[np.r_[ix,r]])[0]
        report["local"] = partition(pred,block_diag(b,np.eye(len(r))))
        report["fixed"] = {}
        if methane and name!="Three-full":
            result[rule] = report
            continue
        if methane:
            tag = "CS2+loss285+limited+"+("noCH4" if methane=="off" else "ppb30")
        for label in (tag,tag.replace("CS2","plain")):
            key = ("noiseThree-fourfull" if methane else view+"-four")+label
            target = best("uBandsFullRetry" if methane else "u"+rule+"Gap",key)
            diff = v.data-v.observe(target.y[obs.ix["G395H"]])
            fixed = {}
            for noise in ["correlated","base","formal","broad"]:
                c = total(g,noise)[np.ix_(v.mask,v.mask)]
                forecast = deleted_blocks(diff,np.empty((len(c),0)),np.linalg.cholesky(c),[ix])[0]
                fixed[noise] = partition(forecast,b)
            if methane:
                assert (fixed["correlated"]["retained"]["n"],fixed["correlated"]["extra"]["n"])==(65,355)
            source = "uBandsPred" if methane else "u"+rule+"Pred"
            old = json.loads((U/source/"predictions.json").read_text())
            np.testing.assert_allclose(old[key]["fixed"]["G395H"]["q"],fixed["correlated"]["q"],atol=1.e-6)
            report["fixed"][label] = fixed
        result[rule] = report
        print(rule,"420 rows",report["observed"][0],report["target"],flush=True)
        out.with_name("scatter.json").write_text(json.dumps(result))
    out.with_name("scatter.json").write_text(json.dumps(result,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Detector-wide excess scatter and information in the 4.6 micron region. Calibrated for position given each noise model.")))


if __name__=="__main__":
    run(*sys.argv[1:])
