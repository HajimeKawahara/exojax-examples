"""Sulfur band forecasts for the two weak methane models on the five complete transits."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from band_forecast import estimate, summarize, visit
from detail import Conditional
from instrument_posterior import BANDS, Observation, read, selected, U
from marginal import spots
from odds_table import supported
from solve import best, contamination
from visit_shape import coordinates, diagnose


SHIFT = {"F444W":(4.55,4.85),"MIRI":(6.49,6.94)}


def training(src,n,ref,lw):
    if n==96:
        return lw
    assert n==192
    tag = {"weak":"CS","weakBare":"Omit","upper":"Upper","deep":"Deep"}[ref["model"]]
    job = "uLevelWeights"+tag
    info = read(job,"checks")[src]
    assert ref["labels"]==info["labels"]
    ref["log_z"] = np.array(info["table"])[:,0]
    with np.load(U/job/"weights.npz") as a:
        return a[src]


def point(k,gas):
    label = "noiseThree-drop"+k+gas+"+loss285+limited+ppb30"
    job = "uLeave"+k
    fit = best(job,label)
    data = read("uCameras384","visits")[k][job+"/"+label+"_"+str(int(fit.p[1]))]
    return fit.y/contamination(fit.p,3400),data["windows"][str(BANDS[k][0])]


def predict(k,source,n,rule="Three",control=False,view="full",levels=False,planets=None,shifted=False):
    f,prior = spots(n)
    if isinstance(rule,tuple):
        s,rule = rule
    elif rule in ("Three","Transfer","short"):
        s = selected(("Three" if rule=="short" else rule)+"-full")
    else:
        from instrument_posterior import Sample, noise
        option = {"miri" if k=="MIRI" else "camera":rule}
        s = Sample(subset=[k],cut="full",level="none",**option,
                   covariance=lambda key,w,e:noise(key,w,e,"Three"))
    v,ix = s.obs[k],s.ix[k]
    if rule=="short":
        v = Observation(v.data[:46],v.cov[:46,:46],v.wave[:46])
        ix = ix[:46]
    lo,hi = (SHIFT if shifted else BANDS)[k]
    cut = (lo<=v.wave)&(v.wave<=hi)
    assert cut.sum()==(20 if k=="F444W" else 3)
    if shifted:
        assert planets is not None
        ends = [4.5575,4.8425] if k=="F444W" else [6.567,6.867]
        tol = .001 if rule=="tshirt" else .005 if rule in ("Eureka","TEATRO","CASCADe") else 1.e-6
        np.testing.assert_allclose(v.wave[cut][[0,-1]],ends,atol=tol,rtol=0.)
    other = Observation(v.data,v.cov,v.wave,mask=~cut)
    op = Conditional(v.cov,np.eye(len(cut))[~cut],cut)
    assert op.rank==cut.sum()
    residual = Observation(op.T@v.data,np.eye(op.rank),np.arange(op.rank),project=op.T)
    models,scores = zip(*(point(k,tag) for tag in ("CS2","plain")))
    if planets is None:
        ref = read(source,"reference")
        with np.load(U/source/"draws.npz") as a:
            y = np.vstack([*models,a["y"]])
            p = a["p"]
            pi = a["pi"][a["take"]]
            j = ref["labels"].index(view+"/drop"+k)
            lw = training(source,n,ref,a["lw"])[:,j]
    else:
        y = np.vstack([*models,planets])
    def nodes(o):
        return visit(y,ix,o,order=n,nodes=True)[0]
    rest = nodes(other)
    full = nodes(v)
    diff = nodes(residual)-prior
    err = float(np.max(abs(full-rest-diff)))
    assert err<1.e-6,err
    star = rest-logsumexp(rest,axis=1,keepdims=True)
    norm = -.5*(v.logdet-other.logdet+cut.sum()*np.log(2.*np.pi))
    score = logsumexp(star+diff,axis=1)+norm
    if rule=="Three" and not shifted:
        np.testing.assert_allclose(score[:2],scores,atol=1.e-6,rtol=0.)
    scores = score[:2].tolist()
    score = score[2:]
    kept = logsumexp(rest[2:],axis=1)-.5*(other.logdet+len(other.data)*np.log(2.*np.pi))
    axis = op.T@cut
    h = op.T.T@(axis/np.linalg.norm(axis))
    x,q,d,m,b = coordinates(k,models[0],y,f,(v,op.T,h,ix))
    if planets is not None:
        total = logsumexp(full[2:],axis=1)-.5*(v.logdet+len(v.data)*np.log(2.*np.pi))
        np.testing.assert_allclose(total-kept,score,atol=1.e-7,rtol=0.)
        return kept,score,star[2:],x-m[2:]
    base = lw+ref["log_z"][j]+np.log(pi)
    terms = np.column_stack([np.zeros(len(p)),score,kept,kept+score])
    vals,cov = estimate(base[:,None]+terms,pi)
    t = summarize(vals)
    table = np.column_stack([t.log_z,t.ess,t.peak,np.sqrt(cov.diagonal())])
    state = "uInstPred"+source.removeprefix("uInst").removesuffix("Ref")
    old = read(state,"integrals")[source]["values"]
    visit_key = view+"/"+rule+"/"+k+"/"
    expected = [old[label] for label in (view+"/drop"+k,visit_key+"rest",visit_key+"whole")]
    if n==96:
        r = [ref[name][j] for name in ("log_z","ess","peak","error")]
        np.testing.assert_allclose(table[0],r,rtol=1.e-6,atol=1.e-6)
    else:
        np.testing.assert_allclose(table[[0,2,3]],expected,rtol=1.e-6,atol=1.e-6)
    assert list(map(supported,table[[0,2,3]]))==list(map(supported,expected))
    np.testing.assert_allclose(table[[0,2,3],0],np.array(expected)[:,0],rtol=0.,atol=1.e-5)
    if levels:
        return kept,score,star[2:],x-m[2:]
    raw = diagnose(x,q,d,m[2:],b[2:],t.log_weights[:,[2]],star[2:],pi,[k])[k]
    response = np.linalg.norm(axis)
    np.testing.assert_allclose(h@cut,response,rtol=1.e-9)
    expected_level = np.exp(t.log_weights[:,2])@np.sum(m[2:]*np.exp(star[2:]),axis=1)
    ppm = (x-expected_level)/response
    if control:
        x,q,d,m,b = coordinates(k,models[1],y,f,(v,op.T,h,ix))
        alt = diagnose(x,q,d,m[2:],b[2:],t.log_weights[:,[2]],star[2:],pi,[k])[k]
        assert abs(raw["axis_cdf"]-alt["axis_cdf"])<1.e-7
        raw["alternative"] = alt
    def percentiles(a,col):
        return np.quantile(a,[.16,.5,.84],weights=np.exp(t.log_weights[:,col]),
                           method="inverted_cdf").tolist()
    return dict(test=raw,ppm=ppm,max_error=err,point=scores,table=table.tolist(),
        checked=[bool(supported(z)) for z in table],
        co=[percentiles(p[:,5]+6,i)for i in (0,2,3)],
        cs2=[percentiles(p[:,22]+6,i)for i in (0,2,3)],
        scores=[percentiles(score,i)for i in (0,2)],
        fixed=t.log_z[1]-t.log_z[0],conditional=t.log_z[3]-t.log_z[2])


def run(*sources):
    out = Path(os.environ["MCEG_RESULT"])
    results = {}
    sampling = sources[0]=="sampling"
    if sampling:
        from instrument_posterior import MODES
        sources = sources[1:]
        variants = [v+"/"+k for v in MODES for k in BANDS]
    elif sources[0]=="variants":
        sources = sources[1:]
        variants = ["Three","Transfer","short","Eureka","CASCADe","TEATRO"]
    else:
        variants = None
    for src in sources:
        results[src] = {}
        for name in variants or BANDS:
            view,k = name.split("/") if sampling else ("full",name)
            control = bool(variants) and not sampling
            k,rule = ("MIRI",name) if control else (k,"Three")
            a,b = [predict(k,src,n,rule,control,view)for n in (96,192)]
            assert abs(a["ppm"]-b["ppm"])<1.e-4
            fields = ("axis_p","radius_p","combined_p")
            gap = max(abs(a["test"][z]-b["test"][z])for z in fields)
            if control:
                lo,hi = (r["test"]["alternative"]for r in (a,b))
                assert lo["supported"]==hi["supported"]
                gap = max(gap,*(abs(lo[z]-hi[z])for z in fields))
            delta = abs(np.array(a["table"])[:,0]-np.array(b["table"])[:,0]).max()
            assert max(gap,delta)<1.e-5 and a["checked"]==b["checked"]
            assert a["test"]["supported"]==b["test"]["supported"]
            b["change"] = [gap,delta]
            results[src][name] = b
            print(src,name,b["conditional"],b["test"]["combined_p"],b["checked"],flush=True)
            out.with_name("shapes.json").write_text(json.dumps(results,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Level and remaining shape at two sulfur bands. Interpret only supported predictions on both trajectories.")))


if __name__=="__main__":
    run(*sys.argv[1:])
