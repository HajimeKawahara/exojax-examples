"""Audit guarded predictions for false optimizer termination and block placement."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.sparse import eye

from blocks import splits,scores
from forecast import ROOT,read
from isotopes import load_iso
from observations import Observation,inputs,means,total
from retrieval import fit,forward,penalty
from support import KEYS


def alternatives(obs,origin):
    group = np.floor((obs.wave-origin)/.04).astype(int)
    for fold in range(5):
        test = group%5==fold
        train = np.min(abs(obs.wave[:,None]-obs.wave[test]),axis=1)>=.006
        if obs.project is not None:
            common = np.asarray(obs.project[test].sum(0)).ravel()>0.
            train &= np.asarray(obs.project[:,common].sum(1)).ravel()==0.
        yield fold,train,test,group[test]


def run(layout="repeat"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g,y = inputs(),np.load(ROOT/"score/released.npy")
    c = total(g,"correlated")
    native = eye(len(y),format="csr")
    obs = dict(Means=means(g,c),Native=Observation(y,c,g["wave"],native,g["use"]),
               All=Observation(y,c,g["wave"],native))
    reference = dict(Means="cvBinned",Native="cvNative",All="foldAll")
    _,_,_,predict = load_iso()
    engine = jax.jit(predict)
    values,rows,metrics = {},{},{}
    if layout=="full":
        # Guard against a fold minimum revealing a second solution on the full data.
        audit = read("foldAudit/blocks.npz")
        for name,d in obs.items():
            base = read("iso"+name+"/fits.npz")
            for key in ("uniform",*KEYS):
                label = name+"_"+key
                fn = forward(engine,base[key+"_f"])
                free,p = base[key+"_free"],base[key+"_p"]
                before = base[key+"_chi"]+base[key+"_penalty"]
                seeds = [audit[label+"_fold"+str(i)] for i in range(5)]
                def q(x):
                    z = d.residual(fn(x))
                    return z@z+penalty(x)
                np.testing.assert_allclose(q(p),before,atol=1.e-4)
                a = p.copy()
                a[free] = np.where(a[free]<-8.,-7.,a[free])
                a[1] = 575.
                trials = [a,min(seeds,key=q)]
                if key in ("noCO2","noH2O","clear"):
                    trials.append(max(seeds,key=lambda x:np.linalg.norm(x[3:8]-p[3:8])))
                if key=="clear":
                    trials.extend([audit["Native_clear_fold0"],audit["Native_clear_fold3"]])
                fits = [fit(d,fn,x,free,name=label+"_"+str(i),tol=2.e-8,maxiter=150)
                        for i,x in enumerate(trials)]
                best = min((s for s in fits if s.status>0),key=lambda s:s.cost)
                best.pack(values,label)
                rows[label] = dict(original=before,retry=best.cost,change=before-best.cost,
                                   attempts=[(s.cost,int(s.status)) for s in fits])
                metrics[label] = dict(value=before-best.cost,unit="chi2")
        np.savez(out.with_name("fits.npz"),**values)
        out.with_name("minima.json").write_text(json.dumps(rows,indent=2))
        out.write_text(json.dumps(dict(summary="Full-data fits from interior and guarded minima. Compare each with the original fit.",metrics=metrics)))
        return
    for name,d in obs.items():
        if layout!="repeat" and name=="All":
            continue
        old = read(reference[name]+"/blocks.npz")
        base = read("iso"+name+"/fits.npz")
        split = list(splits(g,d) if layout=="repeat" else alternatives(d,2.89))
        for key in ("uniform",*KEYS):
            if layout!="repeat" and key in ("noNH3","noH2S"):
                continue
            fn = forward(engine,base[key+"_f"])
            label = name+"_"+key
            parts = []
            detail = []
            for fold,train,test,blocks in split:
                sub = Observation(d.data,d.cov,d.wave,d.project,train)
                tag = key+"_fold"+str(fold)
                start = base[key+"_p"].copy()
                free = base[key+"_free"]
                start[free] = base["uniform_p"][free]
                start[3:10] = np.clip(start[3:10],-8.,-.65)
                start[1] = 615. if name=="Means" else 575.
                start[2] = -4.
                fixed = np.setdiff1d(np.arange(len(start)),free)
                start[fixed] = base[key+"_p"][fixed]
                seeds = [start]
                if key=="clear":
                    for t,water,co2 in [(380.,-1.2,-1.1),(510.,-.6,-2.)]:
                        p = start.copy()
                        p[[0,1,3,4]] = (19700.,t,water,co2)
                        seeds.append(p)
                elif layout!="repeat" or key=="noNH3":
                    p = base[key+"_p"].copy()
                    p[3:10] = np.maximum(p[3:10],-8.)
                    p[fixed] = base[key+"_p"][fixed]
                    seeds.append(p)
                solutions = []
                for j,p in enumerate(seeds):
                    trial = name+"_"+tag+"_"+str(j)
                    sol = fit(sub,fn,p,free,name=trial,tol=2.e-8,maxiter=130)
                    if not sol.status:
                        sol = fit(sub,fn,sol.p,free,name=trial+"_retry",tol=2.e-8,maxiter=130)
                    if sol.status:
                        solutions.append(sol)
                sol = min(solutions,key=lambda s:s.cost)
                p = sol.p
                stat = dict(fold=fold,cost=sol.cost,spread=max(s.cost for s in solutions)-sol.cost,
                            opt=float(sol.optimality),nfev=sol.nfev,starts=len(solutions),source="retry")
                if layout=="repeat":
                    prev = old[tag]
                    r = sub.residual(fn(prev))
                    q = r@r+penalty(prev)+(1.e4*max(0.,np.sum(10.**prev[3:10])-.75))**2
                    stat.update(original=q,change=q-sol.cost)
                    if q<=sol.cost+1.e-6:
                        p = prev
                        stat.update(cost=q,source="original")
                if stat["source"]=="original":
                    v = old[key][np.isin(old[key][:,0],np.unique(blocks))]
                else:
                    v = scores(d,fn,sol,train,test,blocks)
                np.testing.assert_array_equal(v[:,0],np.unique(blocks))
                parts.append(v)
                values[name+"_"+tag] = p
                detail.append(stat)
            scoreset = values[label] = np.vstack(parts)
            ref = values[name+"_uniform"]
            np.testing.assert_array_equal(scoreset[:,0],ref[:,0])
            diff = ref[:,1]-scoreset[:,1]
            gain = diff.sum()
            se = diff.std(ddof=1)*np.sqrt(len(diff))
            rows[label] = dict(gain=gain,se=se,folds=detail)
            metrics[label] = dict(value=float(gain),unit="nat")
            print(label,"paired gain",gain,"SE",se,flush=True)
            np.savez(out.with_name("blocks.npz"),**values)
            out.with_name("stability.json").write_text(json.dumps(rows,indent=2))
    out.write_text(json.dumps(dict(summary="Guarded refits from interior starting points. Select the lowest training cost before comparing predictions.",metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
