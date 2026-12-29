"""Apply the fixed three-profile CO rule to a wider sample of planets."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from co_counts import calibrate, digest, U
from odds_table import read, supported
from passbands import Sample
from solve import contamination

assert digest(U/"depot/methods/gaussian_rectangle/rectangle.py")=="b20e5b3b4f1db496763fbed666ff2e148ca77a165e4d00f0269ef03ca03b0e23"
from methods.gaussian_rectangle.rectangle import log_mass

MODELS = ["upper","deep","weak"]
ORDER = [2,0,1]


def design(tag):
    v = Sample(mode=tag,subset=("G395H",))
    g = v.obs["G395H"]
    ref = read("uCOChoice","plans")[tag]
    rows = [ref["direct"]]
    weights = [np.load(U/"uCOChoice/weights.npz")[tag]]
    for side in ("Top","Bottom"):
        src = "uChord"+side
        weights.append(np.load(U/src/"weights.npz")[tag+"_union"])
        rows.append(read(src,"plans")[tag]["union"])
    w = np.stack(weights)
    c = w@g.cov@w.T
    np.testing.assert_allclose(c,np.array(ref["noise"])[ORDER][:,ORDER],atol=1.e-8)
    np.testing.assert_allclose(w@g.data,np.array(ref["scores"])[ORDER],atol=1.e-7)
    lo,hi = np.array([(t["min_A"],t["max_B"]) for t in rows]).T
    saved = read("uCOCounts","tests")[tag]["cases"]["1.0/0.0"]
    n = saved["visits"]
    rule = calibrate(3,lo,hi,n**-.5)
    np.testing.assert_allclose(rule.first,saved["first"])
    np.testing.assert_allclose(rule.second,saved["second"])
    def scores(y):
        return (w@g.observe(y[:,v.ix["G395H"]].T)).T
    return scores,c,lo,hi,rule,n


def quiet(tag):
    from repeat import view
    xi,v,x = view(tag,"Mix-full")
    key = tag+"/nine"
    ref = read("uCONine","plans")[key]
    w = np.load(U/"uCONine/weights.npz")[key]
    c = w@v.cov@w.T
    np.testing.assert_allclose(c,ref["cov"],atol=1.e-7)
    np.testing.assert_allclose(w@x,0.,atol=1.e-6)
    lo,hi = np.array([(p["first"],p["second"]) for p in ref["pairs"].values()]).T
    n = ref["visits"]
    rule = calibrate(3,lo,hi,n**-.5)
    for k,val in rule._asdict().items():
        np.testing.assert_allclose(val,ref["limits"][k],atol=1.e-7)
    return lambda y:(w@v.observe(y[:,xi].T)).T,c,lo,hi,rule,n


def wins(score,cov,rule,n):
    a,b = np.triu_indices(3,1)
    out = []
    for i in range(3):
        use = np.flatnonzero((a==i)|(b==i))
        sign = np.where(a[use]==i,1.,-1.)
        cuts = np.where(sign>0.,rule.first[use],rule.second[use])
        c = cov[np.ix_(use,use)]*np.outer(sign,sign)
        m = np.clip(sign*(score[:,use]-cuts)*np.sqrt(n),-9.,9.)
        p,q = [np.exp(log_mass(m,c,[0.,0.],[19.,19.],axis=j,order=o))
               for j,o in enumerate((80,128))]
        np.testing.assert_allclose(p,q,atol=1.e-6,rtol=0.)
        out.append(q)
    p = np.stack(out,axis=1)
    assert np.all(p.sum(1)<=1.+1.e-8)
    return p


def limits(tag,score,cov,lo,hi,rule,n):
    rng = np.random.default_rng(12843)
    noise = rng.multivariate_normal(np.zeros(3),cov/n,250000)
    groups = [read("uCO"+k+"Time","choices") for k in ("Top","Bottom")]
    labels = [r["A"] for r in groups]+[groups[0]["B"]]
    a,b = np.triu_indices(3,1)
    results = {}
    rows = read("uCOPressure","scores")
    with np.load(U/"uCOPressure/fits.npz") as f:
        for i,cases in enumerate(labels):
            for name in cases:
                key = name.split("/")[1]
                y = f[key+"_y"]/contamination(np.array(rows[key]["p"]),3400)
                u = score(y[None])[0]
                assert (u[a==i]>=lo[a==i]-1.e-6).all() and (u[b==i]<=hi[b==i]+1.e-6).all()
                p = wins(u[None],cov,rule,n)[0]
                sim = noise+u
                def index(j):
                    return np.all(sim[:,a==j]>rule.first[a==j],1)&np.all(sim[:,b==j]<rule.second[b==j],1)
                q = np.array([index(j).mean() for j in range(3)])
                np.testing.assert_allclose(p,q,atol=.004,rtol=0.)
                assert p[i]>=.81 and p.sum()-p[i]<=.01
                results[name] = [u.tolist(),p.tolist(),q.tolist()]
    assert len(results)==9
    return results


def forecast(src,tag,score,cov,lo,hi,rule,n):
    r = read(src,"reference")
    i = MODELS.index(r["model"])
    with np.load(U/src/"draws.npz") as f:
        pars = f["p"]
        np.testing.assert_allclose(pars[:,6],np.log10(3.e-8))
        u = score(f["y"])
        weights = np.exp(f["lw"])
    p = wins(u,cov,rule,n)
    ok = p[:,i]
    wrong = np.delete(p,i,axis=1).sum(1)
    risks = np.c_[ok,wrong,np.maximum(0.,1.-p.sum(1))]
    results = {}
    for label in ("full","means"):
        j = r["labels"].index(label+"/joint" if i==2 else "CO/"+label)
        w = weights[:,j]
        np.testing.assert_allclose([w.sum(),1./(w@w),w.max()],[1.,r["ess"][j],r["peak"][j]])
        train = [r[k][j] for k in ("log_z","ess","peak","error")]
        order = np.argsort(-w)
        core = order[:1+np.searchsorted(w[order].cumsum(),.5)]
        ix = [order[0],core[ok[core].argmin()],core[wrong[core].argmax()]]
        mass = w[:,None]*risks
        mean = mass.sum(0)
        unit = mass/np.maximum(mean,1.e-200)
        ess = 1./np.maximum((unit*unit).sum(0),1.e-200)
        peak = unit.max(0)
        use = supported(train)&(mean>0)&(ess>=100)&(peak<.1)
        results[label] = dict(training=train,average=mean,ess=ess,peak=peak,supported=use,
            fraction=w@((ok<.81)|(wrong>.01)),cases=np.c_[ix,w[ix],pars[ix,1],pars[ix,5],risks[ix],u[ix]])
        print(src,tag,label,mean,use,flush=True)
    return results


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    data = {}
    original = jobs[0]!="quiet"
    if not original:
        jobs = jobs[1:]
    for tag in ("native","means"):
        cfg = design(tag) if original else quiet(tag)
        data[tag] = dict(checks=limits(tag,*cfg),runs={src:forecast(src,tag,*cfg) for src in jobs})
    out.with_name("risk.json").write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Apply the three-class CO test to the original planets and additional reference draws. Quiet star, nominal response, independent future visits.")))


if __name__=="__main__":
    run(*sys.argv[1:])
