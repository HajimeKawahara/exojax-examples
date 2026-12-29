"""Locate the change in integrated odds between opposite CO profiles."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from carbon_origin import Conditional, clean, conditional, filters, stellar, update
from level_weights import estimate, summarize
from orthogonal import line_pairs
from odds_table import compare, read, supported, U


def score(src,job,n,obs,ops,h):
    ref = read(src,"reference")
    ix = [ref["labels"].index("CO/"+k) for k in ("means","native")]
    with np.load(U/src/"draws.npz") as a:
        y,pi = a["y"],a["pi"][a["take"]]
        lw = a["lw"][:,ix]
    gold = np.column_stack([ref[k] for k in ("log_z","ess","peak","error")])[ix]
    if n==192:
        with np.load(U/job/"weights.npz") as a:
            lw = a[src][:,ix]
        gold = np.asarray(read(job,"checks")[src]["table"])[ix]
    base = lw+gold[:,0]
    lp,pred = stellar(y,obs,ops[0],h,n)
    star = logsumexp(lp,axis=1)
    d = star[:,0]-star[:,1]
    np.testing.assert_allclose(d,base[:,1]-base[:,0],atol=1.e-6,rtol=0.)
    cols = dict(means=base[:,0],native=base[:,1])
    for k,op in zip(("band_first","band_last"),ops[1:],strict=True):
        sub = logsumexp(stellar(y,obs,op,h,n)[0],axis=1)
        np.testing.assert_allclose(sub[:,1],star[:,1],atol=1.e-6,rtol=0.)
        cols[k] = base[:,0]+sub[:,0]-sub[:,1]

    # The last case retains everything except the stated direction.
    water = "H2O-CH4"
    old = read(job.replace("LevelWeights","MixLines"),"tails")["results"][src][int(n==192)]
    gold_line = old["CO/means"]["tests"][water]
    prob = np.exp(lp[:,:,1]-star[:,None,1]+lw[:,0,None])
    residual = h[-1]@obs.data-pred[:,:,-1]
    average = np.sum(prob*residual)
    sd = np.sqrt(1.+np.sum(prob*(residual-average)**2))
    np.testing.assert_allclose([average,sd],[gold_line["residual"],gold_line["sd"]],rtol=0.,atol=1.e-7)
    for i,k in enumerate(("raw","CO","COOnly","CS2Only",water)):
        value = h[i:i+1]@obs.data
        for j,label in enumerate(("last","first")):
            l = lp[:,:,j]-star[:,None,j]+lw[:,1-j,None]
            args = dict(keep=[],from_full=True) if j==0 else {}
            q = update(l.ravel(),value,pred[:,:,i].reshape(-1,1),np.eye(1),**args)
            w = logsumexp(q.log_weights.reshape(l.shape),axis=1)
            # Keep the same omitted Gaussian constants as the two endpoints.
            dz = q.log_change+(j-.5)*np.log(2.*np.pi)
            cols[k+"_"+label] = w+gold[1-j,0]+dz

    m,cov = estimate(np.column_stack(list(cols.values()))+np.log(pi[:,None]),pi)
    t = summarize(m)
    table = np.column_stack([t.log_z,t.ess,t.peak,np.sqrt(cov.diagonal())])
    np.testing.assert_allclose(table[:2],gold,atol=1.e-6,rtol=1.e-7)
    w = np.exp(lw[:,1])
    terms = np.array([w@d,w@(lw[:,1]-lw[:,0])])
    assert terms[1]>=-1.e-8
    np.testing.assert_allclose(terms[0]-terms[1],gold[1,0]-gold[0,0],atol=1.e-6,rtol=0.)
    print(src,n,np.round(terms,5),[k for k,r in zip(cols,table) if not supported(r)],flush=True)
    return dict(values=dict(zip(cols,table.tolist())),terms=terms.tolist())


def evaluate(tag):
    obs,op = conditional()
    names,w,_ = filters(obs,op)
    gases,h,c,*_ = clean(obs,op)
    keys,pairs = line_pairs(obs,gases,h,c)
    h = np.vstack([w[names.index("CO")],h[[gases.index(k) for k in ("CO","COOnly","CS2Only")]],
                   pairs[keys.index("H2O-CH4")]])
    np.testing.assert_allclose(h@obs.cov@op.bins.T,0.,atol=1.e-8)
    np.testing.assert_allclose(np.diag(h@obs.cov@h.T),1.,atol=1.e-8)
    band = (obs.wave>=4.5)&(obs.wave<=5.)
    job = "uLevelWeights"+tag
    saved = {}
    for n,args in ((96,{}),(192,dict(rtol=1.e-10))):
        a,b = (Conditional(obs.cov,op.bins,m,**args) for m in (band,~band))
        assert [a.rank,op.rank-b.rank]==read("uCarbonOrigin","scores")["rank"]
        for seed in "AB":
            src = "uGradient"+tag+seed+"Ref"
            entry = score(src,job,n,obs,[op,a,b],h)
            if n==192:
                err = []
                for k,r in entry["values"].items():
                    earlier = saved[src]["values"][k]
                    assert supported(earlier)==supported(r)
                    err.append(abs(r[0]-earlier[0]))
                entry["max_error"] = max(err)
                assert max(err)<1.e-5
                np.testing.assert_allclose(entry["terms"],saved[src]["terms"],atol=1.e-5,rtol=0.)
            saved[src] = entry
    return saved


def report(out):
    groups = []
    for tag in ("Deep","Upper"):
        entries = read("uDetailCO"+tag,"integrals")
        groups.append({k:r["values"] for k,r in entries.items()})
    views = [("native","means")]
    for k in next(iter(groups[0].values())):
        if k.endswith("_first"):
            views.extend([(k,"means"),("native",k)])
        if k.endswith("_last"):
            views.extend([("native",k),(k,"means")])
    rows = list(compare(*groups,views))
    with (U/"uGradAll/comparison.csv").open() as f:
        old, = [r for r in csv.DictReader(f) if r["view"]=="CO/native" and r["relative_to"]=="CO/means"]
    assert rows[0]["stable"]
    for k in ("low","pooled","high","pair_range"):
        assert abs(rows[0][k]-float(old[k]))<1.e-6
    for i in range(1,len(rows),2):
        a,b = rows[i:i+2]
        if a["stable"] and b["stable"]:
            assert abs(a["pooled"]+b["pooled"]-rows[0]["pooled"])<1.e-7
    with out.with_name("scores.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    tag, = sys.argv[1:]
    if tag=="compare":
        report(out)
    else:
        assert tag in ("Deep","Upper")
        out.with_name("integrals.json").write_text(json.dumps(evaluate(tag),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Integrated CO comparison with the region and fixed line directions restored separately. Keep failures of numerical support.")))
