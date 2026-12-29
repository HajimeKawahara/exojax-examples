"""Re-evaluate posterior samples on the dense ExoJAX grid."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from marginal import Atmosphere, DEPTH, GRADIENT, LABELS, TEMPS, likelihood
from passbands import U
from solve import activity, best

sys.path[:0] = [str(U/"depot/methods"/name) for name in ("shared_evidence","two_phase_sampling")]
from integrals import summarize
from poisson_totals import estimate, inclusion


def select(job,count):
    ref = (U/job/"reference.json").is_file()
    path = U/job/("reference.json" if ref else "stats.json")
    meta = json.loads(path.read_text())
    labels = DEPTH if meta.get("model") in GRADIENT else LABELS
    assert meta["labels"]==labels and (ref or meta.get("grid","Grid")=="Grid")
    with np.load(U/job/("draws.npz" if ref else "posterior.npz")) as data:
        p,lw,ll = [data[k] for k in ("p","lw","ll")]
    w = np.exp(lw)
    np.testing.assert_allclose(w.sum(0),1.,atol=1.e-8)
    h = .5*(w[:,:3].mean(1)+w.mean(1))
    pi = inclusion(h,min(count,len(p)))
    rng = np.random.default_rng(meta["seed"]+1182074)
    keep = rng.random(len(pi))<pi
    return p,lw,ll,pi,keep


def verify(engine,forecast,c,t):
    files = {"uRefineFine":"uIPFine","uRefineHigh":"uIPHigh"}
    job = next(j for j,k in files.items() if k==forecast)
    ix = activity(3400)[0]
    errors = {}
    with np.load(U/job/"forecasts.npz") as rows:
        for name in rows.files:
            src,view,tag = name.split("/")
            p = best(src,view+tag).p
            if p[1]!=t or "loss285" not in tag:
                continue
            f = p[15:20][ix]
            mix = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
            diff = np.asarray(engine(p))*mix-rows[name]
            errors[name] = float(np.max(abs(diff)))
            assert errors[name]<2.e-5
    assert errors
    return errors


def run(grid,temps,count,*sources):
    start = time.monotonic()
    out = Path(os.environ["MCEG_RESULT"])
    count = int(count)
    profile = "uIPHigh" if grid=="High" else "uIPFine"
    with np.load(U/profile/"stellar.npz") as f:
        c = f["ratios"][:,list(f["temp"]).index(3400)]-1.
    models = set()
    for job in sources:
        path = U/job/"reference.json"
        model = json.loads(path.read_text())["model"] if path.exists() else None
        models.add(model if model in GRADIENT else None)
    model, = models
    engine = Atmosphere(grid,limit=1,response=profile,model=model)
    terms = likelihood(96,svd=True,stellar=c,instrument="co" if model else False)
    samples = {j:select(j,count) for j in sources}
    records,parts = {},{}
    for t in map(int,temps.split(",")):
        assert t in TEMPS
        engine.load.cache_clear()
        engine.load(t)
        if model and t==510:
            assert grid=="Fine"
            k = "uCOAnchor/noiseThree-fullCO-"+model+"-4-30@ppb30_510"
            p = np.array(json.loads((U/"uCOFine/errors.json").read_text())[k]["p"])
            f = p[15:20][activity(3400)[0]]
            mix = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
            with np.load(U/"uCOFine/forecasts.npz") as rows:
                diff = np.asarray(engine(p))*mix-rows[k]
            records[t] = {k:float(np.max(abs(diff)))}
            assert records[t][k]<2.e-5,records
        elif not model and grid in ("Fine","High"):
            records[t] = verify(engine,profile,c,t)
        for source,(p,_,ll,_,use) in samples.items():
            take = np.flatnonzero(use&(p[:,1]==t))
            change = np.empty_like(ll[take])
            for i,k in enumerate(take):
                change[i] = np.asarray(terms(engine(p[k])))-ll[k]
            assert np.isfinite(change).all()
            parts[source+"_"+str(t)] = np.column_stack([take,change])
            print(t,source,len(take),round(time.monotonic()-start,1),flush=True)
    np.savez(out.with_name("delta.npz"),**parts)
    out.with_name("check.json").write_text(json.dumps(dict(sources=sources,count=count,grid=grid,errors=records)))
    out.write_text(json.dumps(dict(summary="Dense ExoJAX transfer at selected posterior states. Combine probabilities before interpreting changes.")))


def combine(count,temps,*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    selected = list(map(int,temps.split(",")))
    by_source = {}
    for job in jobs:
        check = json.loads((U/job/"check.json").read_text())
        assert int(count)==check["count"]
        with np.load(U/job/"delta.npz") as data:
            for key in data.files:
                source,t = key.rsplit("_",1)
                if int(t) in selected:
                    by_source.setdefault(source,[]).append(data[key])
    rows = {}
    for source,tables in by_source.items():
        p,lw,_,pi,use = select(source,int(count))
        a = np.vstack(tables)
        a = a[a[:,0].argsort()]
        mask = np.isin(p[:,1],selected)
        ix = np.flatnonzero(use&mask)
        np.testing.assert_array_equal(ix,a[:,0])
        base = lw[ix]
        parts,cov = estimate(np.column_stack([base,base+a[:,1:]]),pi[ix])
        est = summarize(parts)
        before,after = np.split(est.log_z,2)
        v,w = np.split(np.exp(est.log_weights),2,axis=1)
        error = np.sqrt(((v-w)**2).T@(1.-pi[ix]))
        h = np.column_stack([-np.eye(len(LABELS)),np.eye(len(LABELS))])
        np.testing.assert_allclose(error**2,np.diag(h@cov@h.T),atol=1.e-12)
        support = np.exp(lw[mask]).sum(0)
        result = dict(n=len(ix),support=support,control=before-np.log(support),delta=after-before,
                      sd=error,overlap=np.minimum(v,w).sum(0),shift_t=(w-v).T@p[ix,1],
                      ess=est.ess[len(LABELS):],peak=est.peak[len(LABELS):])
        print(source,len(ix),np.round(result["delta"],3),flush=True)
        rows[source] = {k:x.tolist() if hasattr(x,"tolist") else x for k,x in result.items()}
    out.with_name("shifts.json").write_text(json.dumps(dict(temps=selected,labels=LABELS,rows=rows)))
    out.write_text(json.dumps(dict(summary="Ratio estimates for numerical changes on common subsamples. Standard errors condition on the original integration.")))


if __name__=="__main__":
    if sys.argv[1]=="combine":
        combine(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
