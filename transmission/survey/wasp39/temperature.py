"""Integrate the binned and native data separately on nested temperature grids."""
from collections import Counter
import gc
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from methods.shared_evidence.integrals import summarize
from scipy.special import logsumexp

from detail import Detail, quantiles
from measure import CASES
from model import load_band, NAMES
from noise import Noise
from run import WORK, digest
from score import read_forecast, table
from sensitivity import opened


def proposals(jobs):
    params,volumes,groups = [],[],[]
    counts = Counter()
    for job in jobs:
        record = json.loads((WORK/job/"sampling.json").read_text())
        for model,r in record.items():
            key = (model,r["block"],r["sampling"])
            file = WORK/job/f"{model}.npz"
            assert digest(file)==r["sha256"]
            with np.load(file) as f:
                p,v = f["p"],f["log_base"]
            params.append(p)
            volumes.append(v)
            groups.extend([(*key,counts[key])]*len(p))
            counts[key] += 1
    assert set(counts.values())=={2}
    p = np.concatenate(params)
    assert len(np.unique(p,axis=0))==len(p)
    model,block,mode,repeat = np.asarray(groups).T
    return p,np.concatenate(volumes),model,block=="wide",mode=="N",repeat.astype(int)


def spectra(band,p,stride,size):
    """Load at most eleven adjacent nodes at once. Include the shared endpoints."""
    pred = np.empty((len(p),size),np.float32)
    slots = np.minimum(np.floor((p[:,1]-600.)/(187.5*stride)).astype(int),4//stride-1)
    assert np.all((p[:,1]>=600.)&(p[:,1]<=1350.))
    config = json.loads((WORK/f"grid{band}F/grid.json").read_text())
    np.testing.assert_array_equal(config["temps"],np.linspace(600.,1350.,41))
    for slot in np.unique(slots):
        first = 10*stride*int(slot)
        nodes = slice(first,first+10*stride+1,stride)
        ix = np.flatnonzero(slots==slot)
        print(band,nodes,len(ix),flush=True)
        forward,high,data = load_band(band,"opt"+band+"F",verify=True,temperature_slice=nodes)
        predict = jax.jit(forward)
        for start in range(0,len(ix),32):
            part = ix[start:start+32]
            queue = [predict(x,data) for x in p[part]]
            pred[part] = np.stack([np.asarray(v) for v in queue])
        del queue,predict,forward,high,data
        jax.clear_caches()
        gc.collect()
    return pred


def calculate(t,p,wide,native,stride):
    ll = np.empty((len(p),3))
    for j,band in enumerate("GSM"):
        used = wide if j else np.ones(len(p),bool)
        y = t["y"+band]
        pred = spectra(band,p[used],stride,len(y))
        noise = Noise(t,band,t["B"] if j==0 else None)
        values = np.concatenate([-.5*noise(pred[i:i+256]-y)[0] for i in range(0,len(pred),256)])
        if j==0:
            d = Detail(t)
            gain = d.log_update(y,pred)
            values[native] += gain[native]
            # Retain sufficient quantities to cross-check the two proposal designs.
            _,f = read_forecast(WORK/"freeze1")
            basis = f["filters"][:,1,0]/d.e
            projection = pred@basis.T-basis@y
            ix = np.flatnonzero(native)[::257]
            direct = -.5*Noise(t,"G")(pred[ix]-y)[0]+.5*(d(y)@d(y))
            np.testing.assert_allclose(values[ix],direct,rtol=0.,atol=1.e-7)
        ll[used,j] = values
        del pred
    ll[~wide,1:] = 0.
    return np.cumsum(ll,axis=1),gain,projection


def evaluate(step,*jobs):
    out = Path(os.environ["W39_JOB"])
    stride = int(step)
    assert stride in (1,2,4)
    _,t = opened()
    p,volume,model,wide,native,repeat = proposals(jobs)
    ll,gain,projection = calculate(t,p,wide,native,stride)
    np.savez(out/"likelihood.npz",ll=ll,gain=gain,projection=projection,jobs=jobs)
    stats,rows,marginals = {},[],[]
    for m in dict.fromkeys(model):
        keep = model==m
        which = native[keep,None]*3+np.arange(3)
        valid = wide[keep,None]==(np.arange(3)>0)
        mass = np.full((keep.sum(),6),-np.inf)
        np.put_along_axis(mass,which,np.where(valid,ll[keep]+volume[keep,None],-np.inf),axis=1)
        est = summarize(mass-np.log(2.))
        reps = np.stack([logsumexp(mass[repeat[keep]==k],axis=0) for k in range(2)])
        stats[m] = est,reps
        print(m,np.round(est.log_z,3),np.round(est.ess),flush=True)
        for k,case in enumerate(CASES):
            for i,label in enumerate(NAMES):
                if label==m:
                    continue
                for j,mode in enumerate(("B","N")):
                    q = quantiles(p[keep,i],est.log_weights[:,k+3*j])
                    marginals.append((m,case,mode,label,*q))
    full,ref = stats.pop("all")
    for m,(est,rep) in stats.items():
        odds = full.log_z-est.log_z
        delta = odds[3:]-odds[:3]
        span = np.ptp(np.diff((ref-rep).reshape(2,2,3),axis=1)[:,0],axis=0)
        for k,case in enumerate(CASES):
            idx = [k,k+3]
            ess = min(min(x.ess[idx]) for x in (full,est))
            peak = max(max(x.peak[idx]) for x in (full,est))
            stable = ess>=200 and peak<=.05 and span[k]<=max(.5,.1*abs(delta[k]))
            rows.append((18.75*stride,m,case,*odds[idx],delta[k],delta[k]-delta[0],
                         ess,peak,span[k],stable))
    table(out,"odds.csv","step_K gas case lnK_B lnK_N update interaction min_ess peak replicate_span stable",rows)
    table(out,"marginals.csv","model case sampling parameter q16 q50 q84",marginals)


def audit(*runs):
    """Cross-check the direct integrals with both designs and the frozen GS filter."""
    from scipy.special import ndtr
    from detail import paired
    from pool import balance

    out = Path(os.environ["W39_JOB"])
    with np.load(WORK/runs[0]/"likelihood.npz") as f:
        jobs = f["jobs"].tolist()
    p,v,model,wide,native,repeat = proposals(jobs)
    base = np.where(wide[:,None]==(np.arange(3)>0),v[:,None],-np.inf)
    # Compare independent B/N pairs with the union of all four designs.
    pooled = base.copy()
    books = [{"proposal":jobs[j:j+2]} for j in range(0,len(jobs),2)]
    for m in dict.fromkeys(model):
        use = model==m
        pooled[use] = balance(m,books,p[use],base[use])
        for i in (0,1):
            ix = use&(repeat==i)
            base[ix] = balance(m,books[2*i:2*i+2],p[ix],base[ix])
    rows,modes = [],[]
    for run in runs:
        with np.load(WORK/run/"likelihood.npz") as f:
            assert jobs==f["jobs"].tolist()
            gain = f["gain"]
            ll = f["ll"]-native[:,None]*gain[:,None]
            proj = f["projection"]
        for m in dict.fromkeys(model):
            use = model==m
            est = paired(pooled[use],ll[use],gain[use])
            reps = []
            for i in (0,1):
                ix = use&(repeat==i)
                reps.append(paired(base[ix],ll[ix],gain[ix]))
            z_rep = np.stack([x.log_z for x in reps])
            if m=="all":
                full,reference = est,z_rep
                continue
            z = full.log_z-est.log_z
            spread = np.ptp(np.diff((reference-z_rep).reshape(2,2,3),axis=1)[:,0],axis=0)
            r = np.exp(est.log_weights[:,1])*ndtr(proj[use,NAMES.index(m)-4])
            tail = r.sum()
            r /= tail
            rows.append((run,m,*(z[3:]-z[:3]),min(min(x.ess) for x in (full,est)),
                         max(max(x.peak) for x in (full,est)),tail,1./(r@r),r.max(),*spread))
            high = p[:,NAMES.index("CO")]>-2.
            for k in (1,2):
                for j,label in enumerate(("B","N")):
                    col = k+3*j
                    w = np.exp(est.log_weights[high[use],col])
                    direct,both = [],[]
                    for i,rep in enumerate(reps):
                        ix = use&(repeat==i)
                        sel = ix&wide&(native==j)
                        l = v[sel]+ll[sel,k]+j*gain[sel]
                        direct.append(np.exp(logsumexp(l[high[sel]])-logsumexp(l)))
                        both.append(np.exp(rep.log_weights[high[ix],col]).sum())
                    modes.append((run,CASES[k],label,*direct,*both,w.sum(),w.sum()**2/(w@w)))
    table(out,"balance.csv","grid gas G GS GSM min_ess peak tail_GS tail_ess tail_peak span_G span_GS span_GSM",rows)
    table(out,"modes.csv","grid case sampling direct1 direct2 pair1 pair2 pooled high_ess",modes)


if __name__=="__main__":
    if sys.argv[1]=="audit":
        audit(*sys.argv[2:])
    else:
        evaluate(*sys.argv[1:])
