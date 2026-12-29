"""Integrated band forecasts on the five spent visits."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp, ndtr

from errors import selected
from marginal import LABELS, spots
from native import archived
from passbands import VISITS, U
from solve import activity

D = U/"depot/methods"
sys.path[:0] = [str(D/s) for s in ("shared_evidence","deleted_blocks","two_phase_sampling")]
from integrals import summarize
from deletion import deleted_blocks
from poisson_totals import estimate


def visit(y,ix,v,cut=None,order=96,split=False,nodes=False):
    assert not (nodes and (split or cut is not None))
    assert not (split and cut is not None)
    f,w = spots(order)
    if v.project is None:
        ix = ix[v.mask]
    else:
        assert cut is None and v.project.shape[1]==len(ix)
    c = activity(3400)[1][ix,None]
    colors = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
    left,s,right = np.linalg.svd(colors,full_matrices=False)
    left,right = left[:,:8],s[:8,None]*right[:8]
    np.testing.assert_allclose(left@right,colors,atol=1.e-12,rtol=0.)
    op = v.white(np.eye(len(ix)) if v.project is None else v.project.toarray())
    if cut is not None:
        # Full red-end residual with weight on one common depth shift.
        assert np.array_equal(v.wave[~cut],v.wave[:np.sum(~cut)])
        d = op@cut.astype(float)
    ll,tail = [],[]
    for i in range(0,len(y),48):
        a = y[i:i+48,ix,None]*left
        r = v.white(v.data)[None,:,None]-(op@a)@right
        if cut is not None:
            z = np.einsum("ijk,j->ik",r,d)/np.linalg.norm(d)
            r = r[:,~cut]
        m = w-.5*np.einsum("ijk,ijk->ik",r,r)
        ll.append(m if nodes else logsumexp(m.reshape(len(m),2,order),axis=2) if split else logsumexp(m,axis=1))
        if cut is not None:
            tail.append(np.sum(np.exp(m-ll[-1][:,None])*ndtr(z),axis=1))
    return np.concatenate(ll),np.concatenate(tail) if tail else None


def check(y,full,small,k):
    v,t = full.obs[k],small.obs[k]
    cut = ~t.mask[v.mask]
    np.testing.assert_allclose(v.cov[np.ix_(~cut,~cut)],t.cov,atol=1.e-7)
    a = y[0,full.ix[k]]
    pred, = deleted_blocks(v.data-v.observe(a),np.zeros((len(v.data),0)),v.L,[np.where(cut)[0]])
    np.testing.assert_allclose(pred.logpdf,v.logp(a)-t.logp(a),atol=1.e-6,rtol=0.)
    return -.5*(v.logdet-t.logdet+cut.sum()*np.log(2.*np.pi))


def run(src):
    out = Path(os.environ["MCEG_RESULT"])
    if src=="check":
        a = archived()
        z,pi = np.zeros(len(LABELS)),np.ones(len(a["p"]))
    else:
        a = dict(np.load(U/src/"draws.npz"))
        z = np.array(json.loads((U/src/"reference.json").read_text())["log_z"])
        pi = a["pi"][a["take"]]
    y = a["y"]
    records,cache = {},{}
    for law in ("Edge","Transfer"):
        standard,wide = selected(law),selected(law+"-full")
        inputs = {"four":("G395H","F444W"),"six":["MIRI"],"previous":VISITS[1:]}
        def value(obs,k):
            v,ix = obs.obs[k],obs.ix[k]
            key = v if k!="G395H" else (k,v.mask.tobytes())
            if key not in cache:
                cache[key] = visit(y,ix,v)[0]
            return cache[key]
        def score(s,j,diff,norm,cdf=None):
            mass = a["lw"][:,j]
            vals = np.column_stack((mass,mass+diff))
            est = summarize(vals)
            _,cov = estimate(vals+np.log(pi)[:,None],pi)
            w = np.exp(est.log_weights[:,1])
            data = dict(logp=norm-est.log_z[1],log_train=z[j]+est.log_z[1],
                        ess=est.ess.tolist(),peak=est.peak.tolist(),
                        selection_sd=np.sqrt(np.diag(cov)).tolist(),mean_t=w@a["p"][:,1],
                        cs2_above_point1=w@(a["p"][:,22]>-7.))
            if cdf is not None:
                data["depth_percentile"] = w@cdf
            records[law+"-"+s] = data
            print(law,s,round(data["logp"],2),round(est.ess[1]),round(est.peak[1],3),flush=True)
        for sub,obs in (("native",standard),("full",wide)):
            j = LABELS.index(law+"-"+sub)
            calc = sum(value(obs,k) for k in VISITS)
            error = np.max(abs(a["ll"][:,j]-calc))
            assert error<1.e-6,error
            print(law,sub,"max error",error,flush=True)
        j = LABELS.index(law+"-native")
        changes = {}
        for s,keys in inputs.items():
            small = selected(law+"-"+s)
            delta = sum(value(small,k)-value(standard,k) for k in keys)
            norm = sum(check(y,standard,small,k) for k in keys)
            changes[s] = delta,norm
            score(s,j,delta,norm)
        score("both",j,*[x+b for x,b in zip(changes["four"],changes["six"])])
        j = LABELS.index(law+"-full")
        v = wide.obs["MIRI"]
        for limit in (11,12):
            cut = v.wave>limit
            logp,cdf = visit(y,wide.ix["MIRI"],v,cut)
            norm = -np.log(v.L.diagonal()[cut]).sum()-.5*cut.sum()*np.log(2.*np.pi)
            if limit==12:
                np.testing.assert_allclose(logp,value(standard,"MIRI"),atol=1.e-6,rtol=0.)
                np.testing.assert_allclose(check(y,wide,standard,"MIRI"),norm,atol=1.e-7)
            score("red"+str(limit),j,logp-value(wide,"MIRI"),norm,cdf)
    out.with_name("predictions.json").write_text(json.dumps(records))
    out.write_text(json.dumps(dict(summary="Internal predictive densities on "+src+". Check weights and agreement before use.")))


if __name__=="__main__":
    run(sys.argv[1])
