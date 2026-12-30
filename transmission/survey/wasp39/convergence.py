"""Check paired log odds on refined grids using both reference posteriors as proposals."""
import gc
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.special import logsumexp, softmax

from detail import Detail
from measure import CASES
from model import load_band
from noise import Noise
from posterior import draws, MODELS
from run import WORK
from score import table
from sensitivity import opened


def sample(t, jobs, size):
    rng = np.random.default_rng(312014)
    d = Detail(t)
    groups, params, spectra = [], [], []
    offset = 0
    models = [json.loads((WORK/j/"replay.json").read_text()).keys() for j in jobs]
    for model in MODELS:
        # Use the paired proposals when available. Each already includes the original draws.
        sources = [j for j,keys in zip(jobs,models) if model in keys][-2:]
        assert len(sources)==2
        print(model,sources,flush=True)
        p, base, mu, ll, _ = draws(sources,model)
        native = d.log_update(t["yG"],mu[:,:len(d.j)])
        for j,case in enumerate(CASES):
            joint = (ll+base)[:,j]
            w = softmax(np.column_stack((joint,joint+native)),axis=0)
            q = w.mean(1)
            i = rng.choice(len(p),size=size,p=q)
            groups.append((model,case,offset+np.arange(size),w[i]/q[i,None]))
            params.append(p[i])
            spectra.append(mu[i])
            offset += size
    p, index, inverse = np.unique(np.vstack(params),axis=0,return_index=True,return_inverse=True)
    return p, np.vstack(spectra)[index], [(m,c,inverse[i],r) for m,c,i,r in groups]


def correction(diff, ratio):
    """Estimate changes of the two log integrals with a shared sample."""
    a = np.log(ratio)
    b = a+diff
    delta = logsumexp(b,axis=0)-logsumexp(a,axis=0)
    w = softmax(b,axis=0)
    influence = np.diff(w-softmax(a,axis=0),axis=1)[:,0]
    se = np.std(influence,ddof=1)*np.sqrt(len(w))
    return delta, se, np.min(1./(w**2).sum(0)), np.max(w)


def predict_grid(b, grid, p, ref):
    if grid=="F":
        from temperature import spectra
        return spectra(b,p,1,ref.shape[1])
    predict, _, data = load_band(b,"opt"+b+grid,verify=True)
    evaluate_band = jax.jit(predict)
    new = np.empty_like(ref)
    for i in range(0,len(p),32):
        queue = [evaluate_band(x,data) for x in p[i:i+32]]
        new[i:i+len(queue)] = np.stack([np.asarray(v) for v in queue])
    return new


def evaluate(grid, size, *jobs):
    out = Path(os.environ["W39_JOB"])
    _, t = opened()
    p, old, groups = sample(t,jobs,int(size))
    print("Unique atmospheres",len(p),flush=True)
    cuts = np.cumsum([len(t["w"+b]) for b in "GS"])
    gains = {}
    for b,ref in zip("GSM",np.split(old,cuts,axis=1)):
        new = predict_grid(b,grid,p,ref)
        def shift(noise, updated):
            return .5*(noise(ref-t["y"+b])[0]-noise(updated-t["y"+b])[0])
        if b=="G":
            gains["B"] = shift(Noise(t,"G",t["B"]),new)
        gains[b] = shift(Noise(t,b),new)
        print(b,np.max(np.abs(new-ref)),flush=True)
        del new
        jax.clear_caches()
        gc.collect()
    rows, full = [], {}
    for model,case,i,ratio in groups:
        changes = np.column_stack((gains["B"][i],gains["G"][i]))
        for b in case[1:]:
            changes += gains[b][i,None]
        delta,se,ess,peak = correction(changes,ratio)
        if model=="all":
            full[case] = delta,se,ess,peak
            continue
        x,s,n,w = full[case]
        odds = x-delta
        rows.append((model,case,*odds,odds[1]-odds[0],np.hypot(s,se),min(n,ess),max(w,peak)))
    table(out,"change.csv","gas case shift_lnK_B shift_lnK_N shift_update subsampling_se min_ess peak",rows)


if __name__=="__main__":
    evaluate(*sys.argv[1:])
