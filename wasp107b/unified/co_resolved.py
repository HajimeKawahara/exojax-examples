"""Change the response and blocked stellar counts for the admitted CO examples."""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from chord import counts, support, Sulfur, TEMPS, U, VARIANTS
from co_cases import cases, SHAPE
from co_family import MODELS, cuts
from co_risk import calibrate, wins, read
from molecular import band, layout
from robust import design, view
from strata import pattern


def bank(out,jobs):
    examples = {k:(r,y) for k,r,(y,_) in cases(jobs) if r["admit"]}
    engine = Sulfur()
    nu = np.asarray(engine.arts[0].nu_grid)
    waves = layout()[0]["G395H"]
    keys,old,z = [],[],[np.ones_like(nu)]
    for t in sorted({int(v[0]["temperature"]) for v in examples.values()}):
        lines,mass = engine.traces(t,["CS2"])
        fn = None
        for key,(r,y) in examples.items():
            if t!=r["temperature"]:
                continue
            job,name = key.split("/")
            p = np.array(read(job,"scores")[name]["p"])
            if fn is None:
                fn = band(engine,0,p,lines,mass)
            f = pattern(engine.pressure,SHAPE[r["profile"]])
            z.append(fn(np.ones(8),p,curve=f))
            old.append(y[waves])
            keys.append(key)
        del fn,lines,mass
    light = {}
    assert len(keys)==29
    y = np.column_stack(z)
    for v in VARIANTS+["fine"]:
        args = ("base",10,21) if v=="fine" else (v,5,9)
        a,b = counts(nu,y,*args)
        q = a[:,:,TEMPS.index(4400)]
        np.testing.assert_allclose(q,b[:,:,TEMPS.index(4400)],atol=1.e-6,rtol=0.)
        if v=="base":
            diff = abs(q[:,1:]-np.array(old).T).max()
            assert diff<1.e-5
        print(v,a.shape,flush=True)
        light[v] = np.stack([a,b])
    np.savez(out.with_name("light.npz"),**light)
    out.with_name("cases.json").write_text(json.dumps(dict(keys=keys,max_error=diff,star=TEMPS)))
    return "Reconstructed all 29 G395H reference spectra. Two stellar grids, nine responses and fine quadrature."


def variants(tag,keys,table):
    _,v,_ = view(tag,"Mix-full")
    mask = v.mask if v.project is None else slice(None)
    info = read(table,"cases")
    ids = [1+info["keys"].index(k) for k in keys]
    assert info["star"]==TEMPS
    with np.load(U/table/"light.npz") as f,np.load(U/"uWeakShift/forecasts.npz") as c:
        for k in VARIANTS+["fine"]:
            for i,m in enumerate(f[k]):
                d = m[mask]
                b = d[:,ids]
                y = b[:,:,TEMPS.index(4400)]
                if not i and k!="fine":
                    yield k+"-channel",(y,c[k][mask])
                yield k+"-"+str(i),(y,d[:,0],b)


def challenge(key,groups,table):
    tag = key.split("/")[0]
    _,v,_ = view(tag,"Mix-full")
    ref = read("uCOStars","plans")[key]
    assert ref["count"]==list(map(len,groups.values()))
    n = ref["visits"]
    with np.load(U/"uCOStars/weights.npz") as f:
        w = np.stack([f[key+"/"+p] for p in ref["pairs"]])
    cov = w@v.cov@w.T
    np.testing.assert_allclose(np.diag(cov),1.,atol=1.e-7)
    if v.project is not None:
        w = w@v.project
    if len(w)==3:
        a,b = np.array([[s["min_A"],s["max_B"]] for s in ref["pairs"].values()]).T
        rule = calibrate(3,a,b,n**-.5)
        np.testing.assert_allclose(rule.first,ref["limits"]["first"])
    else:
        cut = ref["pairs"]["deep-weak"]["cut_A"]
    result = {}
    for side,(profile,keys) in enumerate(groups.items()):
        choices,rows = [],[]
        for label,(y,r,*blocked) in variants(tag,keys,table):
            disk = 1.+.05*(r-1.)
            for i,k in enumerate(keys):
                chord = disk if not blocked else 1.+.05*(blocked[0][:,i]/y[:,i,None]-1.)
                for j,(a,b) in enumerate(combinations(range(len(groups)),2)):
                    if side not in (a,b):
                        continue
                    sign = 1. if side==b else -1.
                    s = support(sign*w[j]*y[:,i],disk,chord)
                    z = w@(y[:,i]*chord[:,s.chord]/(disk@s.disk))
                    np.testing.assert_allclose(z[j],sign*s.value,atol=1.e-7)
                    rows.append(z)
                    choices.append(dict(key=k,pair=j,model=label,disk=s.disk,chord=int(s.chord)))
        if len(w)==3:
            p = wins(np.array(rows),cov,rule,n)
            power,error = p[:,side],np.delete(p,side,axis=1).sum(1)
        else:
            p = norm.cdf((np.array(rows)[:,0]-cut)*np.sqrt(n))
            power = p if side==0 else 1.-p
            error = 1.-power
        result[profile] = dict(power=power.min(),error=error.max(),
            low=choices[power.argmin()],high=choices[error.argmax()])
    return result


def fit(out,key,table,steps):
    tag,mode = key.split("/")
    groups = {m:[] for m in MODELS}
    fixed = read("uCOFixedContrast","point")["tests"]
    local = read("uCOFixedContrastLocal","local")["tests"]
    for k,r in read("uCOFixedRisk","risks").items():
        if not r["admit"]:
            continue
        if mode=="ordinary64" and (not r["ordinary"] or min(fixed[k]["max_tail"],
                local[k.split("/")[0]+"/"+k]["tail"])<=.05):
            continue
        groups[r["profile"]].append(k)
    groups = {m:x for m,x in groups.items() if x}
    ref = dict(count=list(map(len,groups.values())),pairs={},witnesses=challenge(key,groups,table))
    rng = np.random.default_rng(9701)
    weights = {}
    for a,b in combinations(groups,2):
        x = list(variants(tag,groups[a]+groups[b],table))
        name = a+"-"+b
        p,h = design(tag,"Mix-full",None,len(groups[a]),int(steps),rng,[t for _,t in x])
        assert h is not None and max(p["sd"].values())<=1.+1.e-7
        ref["pairs"][name],weights[name] = p,h
        print(key,name,p["lower"],p["upper"],flush=True)
    if len(groups)==2:
        ref.update(visits=p["reference"]["n"],shared=p["reference"]["counts"]["0.01"])
    else:
        a,b = np.array([[s["min_A"],s["max_B"]] for s in ref["pairs"].values()]).T
        n,rule = cuts(a,b)
        shared = int(np.ceil(.99*n/(1.-.01*n))) if n<100 else None
        ref.update(visits=n,shared=shared,limits=rule._asdict())
    out.with_name("plans.json").write_text(json.dumps(ref,default=lambda x:x.tolist(),allow_nan=False))
    np.savez(out.with_name("weights.npz"),**weights)
    return "Test nominal filters on feasible stars. Choose common directions with stellar and instrumental uncertainties. "+key


if __name__=="__main__":
    path = Path(os.environ["MCEG_RESULT"])
    msg = bank(path,sys.argv[2:]) if sys.argv[1]=="bank" else fit(path,*sys.argv[1:])
    path.write_text(json.dumps(dict(summary=msg)))
