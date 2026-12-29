"""Global fit, simultaneous short runs and local prediction after deleting blocks."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import numpy as np
from scipy.linalg import block_diag
from scipy.stats import chi2, norm

import joint_check
from passbands import U, WINDOWS
from family import observation
from solve import STEP
from trial import digest

METHOD = U/"depot/methods/deleted_blocks"
assert digest(METHOD/"deletion.py")=="369ec834939d9b88692019b0b105e58681e7dbb2e3f1766c1dbcd5f913f8b705"
sys.path.insert(0,str(METHOD))
from deletion import deleted_blocks


def profile(job,family,obs):
    # Supply the archived diagnostic with the additional parameter scales
    # and temperature chords from this fit.
    job,_,derivatives = job.partition("+")
    source = U/job
    scores = json.loads((source/"scores.json").read_text())
    cols = {k:v for k,v in scores.items() if k.rsplit("_",1)[0]==family}
    table = {}
    with np.load(source/"fits.npz") as f:
        key = str(f[family+"_best"])
        for k,v in cols.items():
            table[k+"_p"] = np.asarray(v["p"])
            table[k+"_chi"] = sum(v["chi"].values())
            table[k+"_y"] = f[k+"_y"]
        table[family+"_best"] = table[key+"_p"]
        for field in ("jac","free"):
            table[key+"_"+field] = f[key+"_"+field]
    if derivatives:
        with np.load(U/derivatives/"jac.npz") as f:
            jac = f[job+"/"+key]
        assert jac.shape==table[key+"_jac"].shape and np.isfinite(jac).all()
        table[key+"_jac"] = jac
    joint_check.SCALE = np.r_[STEP, np.ones(max(0,len(table[family+"_best"])-len(STEP)))]
    obj = SimpleNamespace(obs=obs.obs,remove={k:v for k,v in obs.remove.items() if k!="G395H"},
                          residual=obs.residual)
    return obj, table, cols[key]


def native_runs(z,basis,parts,wave):
    runs = []
    for k in ("NRS1","NRS2"):
        for width in (1,2,4,8,16,32,64):
            block = parts[k]
            indices = np.lib.stride_tricks.sliding_window_view(block,width)
            r = np.r_[0.,np.cumsum(z)]
            p = np.vstack([np.zeros(basis.shape[1]),np.cumsum(basis,axis=0)])
            a,b = indices[:,0],indices[:,-1]+1
            rms = np.sqrt(width-np.sum((p[b]-p[a])**2,axis=1))
            f = (r[b]-r[a])/rms
            i = abs(f).argmax()
            runs.append((abs(f[i]),k,width,wave[a[i]],wave[b[i]-1],f[i],len(a)))
    peak,detector,width,low,high,stat,_ = max(runs)
    count = sum(v[-1] for v in runs)
    return dict(tested=count,detector=detector,size=width,low=low,high=high,z=stat,
                bonferroni=min(1.,2*count*norm.sf(peak)))


def blocks(obs):
    # Equal row counts within each detector or instrument. Also withhold
    # each former anomaly, then their union. These are descriptive checks.
    for key,rows in obs.rows.items():
        if key=="G395H":
            for j in (0,1):
                ix = rows[obs.obs[key].d==j]
                for i,group in enumerate(np.array_split(ix,20)):
                    yield f"NRS{j+1}:{i}",group
        else:
            for i,group in enumerate(np.array_split(rows,5)):
                yield f"{key}:{i}",group
    union = []
    for k,limits in WINDOWS.items():
        if k not in obs.rows:
            continue
        for a,b in limits:
            ix = obs.rows[k]
            take = ix[(obs.wave[ix]>=a)&(obs.wave[ix]<=b)]
            if len(take):
                yield f"{k}@{a}",take
                union.extend(take)
    if union:
        yield "previous",np.array(union)


def score_deletions(obs,z,basis,bands=False):
    chol = block_diag(*(o.L for o in obs.obs.values()),np.eye(2))
    items = list(blocks(obs))
    if bands:
        ix = obs.rows["MIRI"]
        w = obs.wave[ix]
        items += [("silicate",ix[(w>=8.)&(w<=10.)]),("red",ix[w>10.5])]
    labels,rows = zip(*items)
    tests = deleted_blocks(chol@z,chol@basis,chol,rows)
    record = {}
    for key,ix,pred in zip(labels,rows,tests,strict=True):
        weights = np.linalg.solve(pred.covariance,np.ones(len(ix)))
        sd = weights.sum()**-.5
        record[key] = dict(n=len(ix),q=pred.chi2,logp=pred.logpdf,lo=obs.wave[ix].min(),
                 hi=obs.wave[ix].max(),tail=chi2.sf(pred.chi2,len(ix)),sd=sd,
                 ppm=weights@pred.error/weights.sum(),z=weights@pred.error*sd)
    return record


def evaluate(job,key,obs,rng,delete=True,bands=False):
    d,table,sol = profile(job,key,obs)
    label,z,u,parts,_ = joint_check.basis(d,table,key)
    np.testing.assert_allclose(z@z,sol["cost"],atol=1.e-5)
    result = joint_check.check(d,table,key,rng)
    result.update(normal_shift=float(np.linalg.norm(u.T@z)),parameters=sol["p"],
                  native_scan=native_runs(z,u,parts,obs.wave))
    if delete:
        result["delete"] = score_deletions(obs,z,u,bands)
    return result


def main(job,items,draws="50000",extra=""):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    joint_check.N = int(draws)
    rng = np.random.default_rng(107391)
    output,metrics = {},{}
    for item in items.split(","):
        key,_,view = item.partition("/")
        record = evaluate(job,key,observation(view or key),rng,bands=extra=="silicate")
        output[key] = record
        metrics[key] = dict(value=record["tail"],unit="probability")
        dest.with_name("checks.json").write_text(json.dumps(output,indent=1))
    dest.write_text(json.dumps(dict(summary="Local fit and block deletion diagnostics. Validation status unchanged.",
                                   metrics=metrics)))


if __name__=="__main__":
    main(*sys.argv[1:])
