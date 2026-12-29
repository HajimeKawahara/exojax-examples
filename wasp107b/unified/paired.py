"""Exchange the reduction, covariance and response on common G395H bins."""
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from band_forecast import visit, archived, estimate, summarize
from marginal import LABELS, spots
from observations import Observation
from passbands import U, layout, spec, arrays
from solve import activity


def columns():
    g,_,pub,_ = arrays()
    ids = g["bin_index"]
    a,b = spec("means"),spec("sing")
    assert len(ids)==528 and np.array_equal(ids,np.arange(43,571))
    np.testing.assert_array_equal(pub["wave"][ids],a.wave)
    np.testing.assert_array_equal(pub["strict"][ids],g["coverage"]>=.99)
    assert pub["strict"].sum()==357
    ix = layout()[0]
    yield "full",ix["Sing"],b
    x = dict(E=a,S=Observation(b.data[ids],b.cov[np.ix_(ids,ids)],a.wave))
    for obs,noise,ip in product("ES",repeat=3):
        v = Observation(x[obs].data,x[noise].cov,a.wave,project=x[ip].project)
        yield obs+noise+ip,ix["G395H"] if ip=="E" else ix["Sing"][ids],v


def evaluate(source):
    if source=="check":
        a = archived()
        pi = np.ones(len(a["p"]))
        z = logsumexp(a["ll"],axis=0)
    else:
        a = dict(np.load(U/source/"draws.npz"))
        pi = a["pi"][a["take"]]
        z = np.array(json.loads((U/source/"reference.json").read_text())["log_z"])
    y = a["y"]
    result,err = {},[]
    for name,ix,v in columns():
        ll = visit(y,ix,v)[0]
        if source=="check":
            f,w = spots(96)
            c = activity(3400)[1][ix,None]
            colors = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
            for i in range(0,len(y),7):
                r = v.white(v.data[:,None]-v.observe(y[i,ix,None]*colors))
                err.append(abs(ll[i]-logsumexp(w-.5*(r*r).sum(0))))
        if name=="full":
            full = ll
        ids = np.arange(2,9,3)
        raw = a["lw"][:,ids]+z[ids]+(ll-full)[:,None]
        if name=="EEE":
            err.append(np.max(abs(ll[:,None]-full[:,None]-a["ll"][:,ids-1]+a["ll"][:,ids])))
        assert max(err,default=0.)<1.e-6
        q = summarize(raw)
        _,cov = estimate(raw+np.log(pi)[:,None],pi)
        w = np.exp(q.log_weights)
        if name in ("full","EEE"):
            goal = ids-int(name=="EEE")
            np.testing.assert_allclose(q.log_z,z[goal],rtol=0.,atol=1.e-6)
            np.testing.assert_allclose(w,np.exp(a["lw"][:,goal]),rtol=0.,atol=1.e-6)
        p = a["p"]
        fields = dict(log_z=q.log_z,ess=q.ess,peak=q.peak,sd=np.sqrt(cov.diagonal()),
                      mean_T=w.T@p[:,1],above=w.T@(p[:,6]>=-6.),mean_log=w.T@p[:,[5,6,22]])
        result[name] = {k:v.tolist() for k,v in fields.items()}
        print(source,name,np.round(q.ess,1),flush=True)
    return dict(source=source,error=max(err),results=result)


def fixed(cases):
    from scipy.stats import chi2
    from orthramp import factorize
    from diagnose import native_runs
    from solve import best

    g,_,pub,_ = arrays()
    index = layout()[0]
    views = list(columns())
    for key in ("native","all","singStrict"):
        views.append((key,index["Sing" if key=="singStrict" else "G395H"],spec(key)))
    a = spec("means")
    views.append(("meansStrict",index["G395H"],Observation(a.data,a.cov,a.wave,g["b"],g["coverage"]>=.99)))
    chosen = {case:best(*case.split("/")) for case in cases}
    result = {}
    for label,ix,v in views:
        w = layout()[1][ix]
        x = v.observe(np.column_stack([np.ones_like(w),w,w>3.77,(w>3.77)*w]))
        op = factorize(x,cholesky=v.L)
        a = v.white(x)
        basis = np.linalg.qr(a,mode="reduced")[0]
        parts = {"NRS1":np.flatnonzero(~v.d),"NRS2":np.flatnonzero(v.d)}
        n = len(v.data)
        row = {}
        for case,s in chosen.items():
            r = v.data-v.observe(s.y[ix])
            z = v.white(r)
            c = np.asarray(op.apply(r))
            q,rel = z@z,c@c
            beta = np.linalg.lstsq(a,z,rcond=None)[0]
            check = z-a@beta
            np.testing.assert_allclose(rel,check@check,atol=1.e-7,rtol=0.)
            flat_scan = native_runs(check,basis,parts,v.wave)
            shift = {k:(x[j[[0,-1]]]@beta).tolist() for k,j in parts.items()}
            if label=="all":
                job,key = case.split("/")
                with np.load(U/job/"fits.npz") as f:
                    name = str(f[key+"_best"])
                old = json.loads((U/job/"scores.json").read_text())[name]
                np.testing.assert_allclose(q,old["chi"]["G395H"],atol=1.e-7,rtol=0.)
            scan = native_runs(z,np.zeros((n,0)),parts,v.wave)
            row[case] = dict(n=n,q=q,flat=rel,flat_df=n-4,shift=shift,flat_scan=flat_scan,
                p=2.*min(chi2.sf(q,n),chi2.cdf(q,n)),
                p_flat=2.*min(chi2.sf(rel,n-4),chi2.cdf(rel,n-4)),scan=scan)
        result[label] = row
    for case,s in chosen.items():
        rest = s.cost-result["all"][case]["q"]
        for k in result:
            result[k][case]["total"] = result[k][case]["q"]+rest
        assert result["native"][case]["q"]>=result["EEE"][case]["q"]
    return result


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    if sys.argv[1]=="fixed":
        dest.with_name("points.json").write_text(json.dumps(fixed(sys.argv[2:])))
        dest.write_text(json.dumps(dict(summary="Paired reductions, fixed stellar and planetary spectra. Transfer between views of the same transit.")))
        sys.exit(0)
    results = [evaluate(src) for src in sys.argv[1:]]
    dest.with_name("paired.json").write_text(json.dumps(results))
    dest.write_text(json.dumps(dict(summary="Matched G395H reductions. E is ExoSpecDB and S is Sing. Letters give depths, covariance and response respectively.")))
