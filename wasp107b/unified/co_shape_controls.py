"""Sensitivity of conditional CO differences to widths and isotope ratios."""
import csv
from itertools import product
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np
from orthramp import factorize

from co_structure import groups, clean, Conditional, conditional
from linked_carbon import weights
from widths import change, pattern, Sulfur, U, layout, contamination

VALUES = (1.,.5,2.)
TRIALS = list(product(VALUES,repeat=2))


def spectra(out):
    engine = Sulfur()
    inputs = engine.load(510)
    lines,mass = engine.traces(510,["CS2"])
    keys = {k:tag for k,tag in groups()[0].items() if k.startswith("uJoint")}
    assert len(keys)==36
    configs = {}
    for key,tag in keys.items():
        job,name = key.split("/")
        with np.load(U/job/"fits.npz") as f:
            p = f[name+"_p"]
            groups0 = jnp.asarray(pattern(engine.pressure,tag))
            trace = lines,10.**p[22]*groups0[7:],mass
            configs[key] = p,groups0[:7],trace,contamination(p,3400),f[name+"_y"]
    rows = {k:[] for k in keys}
    for src in ("uWidthsRef","uWidthsHalf","uWidthsDouble"):
        tables = change(inputs,src,"CO")
        for value in VALUES:
            carbon = weights(f"both@{value}")
            for key,(p,curve,extra,color,y) in configs.items():
                z = np.asarray(engine.model(p[:15],curve,tables,extra,carbon=carbon))*color
                if not rows[key]:
                    np.testing.assert_allclose(z,y,atol=1.e-5,rtol=0.)
                rows[key].append(z)
            print(src,value,len(keys),flush=True)
        del tables
    np.savez(out.with_name("spectra.npz"),**rows)
    return "Nine width and isotope combinations at fixed composition."


def compare(out,job,ref,train=False):
    obs,op = conditional()
    w = clean(obs,op)[1]
    cal = obs.cov@w[11:].T
    if train:
        from co_structure import trained
        data = trained(job)
        assert len(data)==8
    else:
        data = dict(np.load(U/job/"spectra.npz"))
    ix = layout()[0]["G395H"][obs.mask]
    x,means = {},{}
    with np.load(U/ref/"spectra.npz") as f:
        for key,ys in data.items():
            z = ys[:,ix].T
            if not train:
                np.testing.assert_allclose(z[:,0],f[key][0,obs.mask],atol=1.e-5,rtol=0.)
            v = (f[key][2]-f[key][3])[obs.mask]/.002
            x[key] = np.c_[z,v]
            q = ((op.bin_operator@(obs.data[:,None]-z))**2).sum(0)
            means[key] = q-q[0]
    with (U/(ref+"Scores")/"contrasts.csv").open() as f:
        expected = {(d["sample"],d["area"]):[float(d[v]) for v in ("distance2","log_ratio")]
                    for d in csv.DictReader(f) if d["removed"]=="both0.001"}
    part = Conditional(obs.cov,op.bins,(obs.wave>=4.50)&(obs.wave<=5.))
    records = {}
    for area,t in (("detail",op.T),("band",part.T)):
        nuisance = t@cal
        residuals = {k:t@np.c_[obs.data[:,None]-v[:,:-1],v[:,-1]] for k,v in x.items()}
        for name,(a,b) in groups()[1].items():
            if a not in x or b not in x:
                continue
            l,r = residuals[a],residuals[b]
            h = np.c_[nuisance,l[:,-1],r[:,-1]]
            design = h/np.linalg.norm(h,axis=0)
            solve = factorize(design,noise_std=np.ones(len(t)))
            m = np.asarray(solve.apply(np.c_[l[:,:-1],r[:,:-1]]))
            np.testing.assert_allclose(design.T@m,0.,atol=1.e-7)
            u,v = np.split(m,2,axis=1)
            d = ((u[:,:,None]-v[:,None,:])**2).sum(0)
            delta = .5*((v*v).sum(0)[None,:]-(u*u).sum(0)[:,None])
            if not train:
                np.testing.assert_allclose([d[0,0],delta[0,0]],expected[name,area],atol=1.e-6)
            raw = [.5*(a[:,:-1]**2).sum(0) for a in (l,r)]
            records[name+"/"+area] = dict(distance2=d.tolist(),log_ratio=delta.tolist(),
                                           raw=(raw[1][None,:]-raw[0][:,None]).tolist(),
                                           first=means[a].tolist(),second=means[b].tolist())
    assert len(records)==(8 if train else 72)
    out.with_name("contrasts.json").write_text(json.dumps(dict(trials=TRIALS,tests=records),allow_nan=False))
    return "Rows and columns index the two opacity settings. First and second are changes in Q on the means."


def refit(restart=None):
    from copy import copy
    from functools import partial
    from sulfur_levels import Layered, Results, fit_case, sample

    engine = Sulfur()
    base = engine.load(510)
    prev = json.loads((U/(restart or "uJointViews")/"scores.json").read_text())
    views = {v:sample(v,False) for v in ("means","sing")}
    out = Results()
    tags = sorted(set(t for t in groups()[0].values() if t.startswith("CO-")))
    assert len(tags)==4
    for i,(width,ratio) in enumerate(TRIALS):
        source = ("Ref","Half","Double")[VALUES.index(width)]
        tables = change(base,"uWidths"+source,"CO")
        model = copy(engine)
        model.model = partial(engine.model,carbon=weights(f"both@{ratio}"))
        for view,obs in views.items():
            for tag in tags:
                hyp = Layered(star=3400,label=tag,trace="CS2",constraint="limited",
                              methane=np.log10(3.e-8))
                key = "noiseThree-"+view+tag
                if restart:
                    x = np.array([prev[key+"_"+str(j)]["p"] for j in range(9)])
                    seeds = [x[i],x[np.argmax(abs(x[:,2]-x[i,2]))]]
                else:
                    seeds = [np.array(prev["noiseThree-"+k+tag+"_510"]["p"]) for k in views]
                label = key+"_"+str(i)
                fit,d = fit_case(label,model,tables,510,obs,hyp,seeds)
                assert fit.status>0 and fit.optimality<20.
                out.add(label,obs,fit,d)
        del tables
    out.save("Settings 0 to 8 index TRIALS. Training fits exclude the extra G395H detail or use Sing.")


def training(out,job):
    from sulfur_levels import sample

    tests = json.loads((U/(job+"Scores")/"contrasts.json").read_text())["tests"]
    data = dict(np.load(U/job/"spectra.npz"))
    costs = {}
    cache = {}
    for name,keys in groups()[1].items():
        if keys[0] not in data:
            continue
        mode = name.split("/")[0]
        if mode not in cache:
            cache[mode] = sample(mode.split("-")[-1],"-" in mode,
                                 mode.startswith("peak"),"MIRI" if mode.startswith("MIRI") else "")
        obs = cache[mode]
        for key,side in zip(keys,("first","second"),strict=True):
            if key not in costs:
                source,tag = key.split("/")
                prev = json.loads((U/source/"scores.json").read_text())[tag]["chi"]
                q = np.array([list(obs.costs(y).values()) for y in data[key]])
                np.testing.assert_allclose(q[0],[prev[k] for k in obs.rows],rtol=0.,atol=1.e-5)
                costs[key] = q-q[0]
            if mode.endswith("means"):
                np.testing.assert_allclose(costs[key][:,0],tests[name+"/detail"][side],atol=1.e-5)
    with out.with_name("costs.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["fit","width","ratio",*obs.rows,"total"])
        for k,v in costs.items():
            w.writerows([k,*p,*r,r.sum()] for p,r in zip(TRIALS,v,strict=True))
    return "Changes in training cost at fixed parameters. The G395H selection depends on the training fit."


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    if sys.argv[1:2]==["refit"]:
        refit(*sys.argv[2:])
        sys.exit()
    if sys.argv[1:2]==["training"]:
        msg = training(dest,sys.argv[2])
    else:
        msg = compare(dest,*sys.argv[1:]) if sys.argv[1:] else spectra(dest)
    dest.write_text(json.dumps(dict(summary=msg)))
