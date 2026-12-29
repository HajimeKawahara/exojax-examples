"""Recondition one selected line contrast under existing noise models."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr

from band_forecast import estimate, summarize
from detail import arrays, conditional, Conditional, U
from four_posterior import read
from native import stellar
from observations import total
from orthogonal import clean, line_pairs

NAME = "H2O-CH4"


def shifted(source, atoms):
    if atoms=="focused":
        j = read(source,"reference")["labels"].index("Edge-means")
        with np.load(U/source/"draws.npz") as a:
            return a["y"],a["lw"][:,[j]],a["pi"][a["take"]]
    with np.load(U/source/"draws.npz") as a, np.load(U/atoms/"draws.npz") as b:
        np.testing.assert_array_equal(a["take"],b["take"])
        lw = a["lw"]
        weight = np.column_stack([lw[:,1]+b["shift"],lw[:,4],lw[:,1]])
        return a["y"],weight-logsumexp(weight,axis=0),a["pi"][a["take"]]


def predict(d,star,m,pi,nominal):
    m -= logsumexp(m)
    w = np.exp(m)
    mu = w@(star*d).sum(1)
    sd = np.sqrt(1.+w@(star*d*d).sum(1)-mu**2)
    sign = np.sign(.5-w@(star*ndtr(d)).sum(1))
    def tail(scale):
        return (star*ndtr(sign*d/scale)).sum(1)
    raw = np.column_stack([m,m+np.log(tail(1.))])
    value,cov = estimate(raw+np.log(pi[:,None]),pi)
    s = summarize(value)
    p = 2.*np.exp(s.log_z[1])
    r = dict(residual=mu,sd=sd,score=mu/sd,p=p,bound=min(1.,64*p),
             ess=s.ess[1],peak=s.peak[1],error=np.sqrt(max(0.,cov[0,0]+cov[1,1]-2.*cov[0,1])))
    if nominal:
        for key in r:
            np.testing.assert_allclose(r[key],nominal[key],atol=1.e-7,rtol=1.e-8)
        def excess(scale):
            return 128.*(w@tail(scale))-.05
        if excess(1.)<0.:
            r["scale"] = brentq(excess,1.,3.)
    r.update(mean_ess=s.ess[0],mean_peak=s.peak[0],mean_error=np.sqrt(cov[0,0]))
    return r


def run(order,*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    g = arrays()[0]
    obs,op = conditional()
    names,V,c,*_ = clean(obs,op)
    keys,W = line_pairs(obs,names,V,c)
    h = W[keys.index(NAME)]
    coef = np.linalg.solve(c[:8,:8],V[:8]@obs.cov@h)
    np.testing.assert_allclose(coef@V[:8],h,atol=1.e-10)
    scale = {k:np.sqrt(coef@v["cov"]@coef) for k,v in read("uLineNoise","noise")["tests"].items()}
    print("Unconditional",scale,flush=True)
    original,results = {},{}
    for k in ("correlated","base","formal","broad","ld"):
        cov = total(g,k)[np.ix_(obs.mask,obs.mask)]
        ref = k=="correlated"
        a = op if ref else Conditional(cov,op.bins)
        assert a.bin_rank==528
        v = h-(h@a.gain)@a.bins
        sd = np.sqrt(v@cov@v)
        np.testing.assert_allclose(v@cov@a.bins.T,0.,atol=1.e-7)
        np.testing.assert_allclose(sd**2,h@a.cov@h,atol=1.e-8)
        np.testing.assert_allclose(np.sqrt(h@cov@h),scale[k],atol=1.e-8)
        if ref:
            np.testing.assert_allclose(v,h,atol=1.e-10)
        row = v[None]/sd
        means = SimpleNamespace(bin_operator=a.bin_operator,T=np.empty((0,len(h))))
        tests = {}
        for item in jobs:
            source,atoms,forecast = item.split(",")
            y,lw,pi = shifted(source,atoms)
            lp,pred = stellar(y,obs,means,row,int(order))
            m = lp[:,:,1]
            z = logsumexp(m,axis=1)
            if ref:
                original[source] = z
            star = np.exp(m-z[:,None])
            d = (row@obs.data)-pred[:,:,0]
            result = {}
            known = read(forecast,source if atoms=="focused" else "forecast")["results"]
            labels = ("Edge",) if atoms=="focused" else ("Mix","Transfer","Edge")
            for label,x in zip(labels,lw.T,strict=True):
                nominal = known[label+"-means"]["lines"][NAME] if ref else None
                result[label] = predict(d,star,x+(z-original[source]),pi,nominal)
            tests[source] = result
            print(k,source,round(sd,4),[round(r["bound"],5) for r in result.values()],flush=True)
        results[k] = dict(sd=sd,tests=tests)
    out.with_name("sensitivity.json").write_text(json.dumps(dict(
        name=NAME,order=int(order),unconditional=scale,coefficients=coef.tolist(),
        results=results),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Selected water minus methane residual. Recondition on the same 528 means for five G395H covariances. Spent data.")))


def point(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    names,V,c,*_ = clean(obs,op)
    keys,W = line_pairs(obs,names,V,c)
    coef = np.linalg.solve(c[:8,:8],V[:8]@obs.cov@W.T)
    original = np.linalg.solve(c[:8,:8],c[:8,:11])
    np.testing.assert_allclose(coef.T@V[:8],W,atol=1.e-10)
    rng = np.random.default_rng(1507834)
    n = 1000000
    sim = np.empty((2,n))
    for j in range(0,n,50000):
        draw = rng.multivariate_normal(np.zeros(8),c[:8,:8],50000)
        for i,b in enumerate((original,coef)):
            sim[i,j:j+len(draw)] = np.max(abs(draw@b),axis=1)
    sim.sort(axis=1)
    def tail(i,x):
        return (n+1.-np.searchsorted(sim[i],abs(x)))/(n+1.)
    rows = {}
    for job in jobs:
        r = read(job,"tests")
        assert r["names"]==names[:11] and r["n"]==n
        for label,m in r["tests"].items():
            assert label not in rows
            data = np.array(m["z"])
            np.testing.assert_allclose(data[:8]@original,data,atol=1.e-8)
            np.testing.assert_allclose(tail(0,abs(data).max()),m["maximum"],atol=1.e-9)
            z = data[:8]@coef
            v = z[keys.index(NAME)]
            j = np.argmax(abs(z))
            rows[label] = dict(water=z[keys.index("H2OOnly")],methane=z[keys.index("CH4Only")],
                contrast=v,bound=min(1.,128.*ndtr(-abs(v))),peak=keys[j],score=z[j],
                max_tail=tail(1,z[j]),earlier=m["ok"])
    out.with_name("point.json").write_text(json.dumps(dict(
        thresholds=sim[:,int(.95*n)].tolist(),name=NAME,tests=rows),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Fixed low methane cases and controls against 64 correlated line contrasts. Exploratory.")))


if __name__=="__main__":
    if sys.argv[1]=="focused":
        from four_posterior import predict as forecast
        out = Path(os.environ["MCEG_RESULT"])
        for src in sys.argv[3:]:
            forecast(src,sys.argv[2],"pairs","focused")
            out.with_name("forecast.json").rename(out.with_name(src+".json"))
        out.write_text(json.dumps(dict(summary="Repeat all 64 conditional forecasts on the focused Edge samples.")))
    elif sys.argv[1]=="point":
        point(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
