"""Sensitivity of gas and CO profile comparisons to the numerical atmosphere grid."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from odds_table import compare, read, supported, U
from reference import estimate, summarize


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    parts,earlier = {},{}
    for job in jobs:
        meta = read(job,"check")
        group = earlier if meta["count"]==512 else parts
        assert meta["count"] in (512,10000)
        with np.load(U/job/"delta.npz") as f:
            for name in f.files:
                src,t = name.split("_")
                assert src in meta["sources"]
                group.setdefault(src,[]).append(f[name])

    records,groups = {},{}
    for src,tables in parts.items():
        ref = read(src,"reference")
        labels = ref["labels"]
        with np.load(U/src/"draws.npz") as f:
            take = f["take"]
            p,pi = f["p"],f["pi"][take]
            original = f["lw"]+ref["log_z"]
        profile = ref["model"] in ("deep","upper")
        if profile:
            stats = np.column_stack([p[:,1],p[:,5],p[:,5]>-1.])
        else:
            atoms = src[:-3]+("SimInput" if src=="uGasFRef" else "CleanAtoms")
            with np.load(U/atoms/"draws.npz") as g:
                np.testing.assert_array_equal(take,g["take"])
                stats = np.column_stack([p[:,1],g["ratio"],p[:,6]>=-6.])
        a = np.vstack(tables)
        a = a[a[:,0].argsort()]
        np.testing.assert_array_equal(a[:,0],np.arange(len(pi)))
        discrepancy = None
        if src in earlier:
            small = np.vstack(earlier[src])
            discrepancy = abs(small-a[small[:,0].astype(int)]).max()
            assert discrepancy<1.e-6
        raw = original+np.log(pi)[:,None]
        mass,cov = estimate(np.column_stack([raw,raw+a[:,1:]]),pi)
        q = summarize(mass)
        n = len(labels)
        err = np.sqrt(cov.diagonal())
        h = np.column_stack([-np.eye(n),np.eye(n)])
        before,after = np.split(np.exp(q.log_weights),2,axis=1)
        change_sd = np.sqrt(((before-after)**2).T@(1.-pi))
        np.testing.assert_allclose(change_sd**2,(h@cov@h.T).diagonal(),atol=1.e-12)
        rows = np.column_stack([q.log_z,q.ess,q.peak,err])
        for i,k in enumerate(("log_z","ess","peak","error")):
            np.testing.assert_allclose(rows[:n,i],ref[k],atol=1.e-8)
        records[src] = dict(labels=labels,rows=rows.tolist(),n=len(p),repeat_error=discrepancy,
            shift_sd=change_sd.tolist(),overlap=np.minimum(before,after).sum(0).tolist(),
            **{("temperature_logCO_above" if profile else "temperature_ratio_above"):
               (np.exp(q.log_weights).T@stats).tolist()})
        for k,v in zip(("reference","dense","matched_reference","matched_dense"),
                       (rows[:n],rows[n:],rows[:n].copy(),rows[n:].copy())):
            if k.startswith("matched"):
                for i in range(n):
                    if not (supported(rows[i]) and supported(rows[n+i])):
                        v[i,1] = 0.
            groups.setdefault(k,{}).setdefault(ref["model"],{})[src] = dict(zip(labels,v))
    assert earlier.keys()<=parts.keys()
    results = {}
    for name,models in groups.items():
        if "deep" in models:
            assert set(models)=={"deep","upper"} and len(parts)==4
            full,cols,bins,sing,drop = labels
            views = ([(v,"")for v in labels]+[(v,drop)for v in labels[:-1]]
                     +[(cols,bins),(full,cols),(sing,cols),(sing,bins)])
            results[name] = dict(upper=list(compare(models["deep"],models["upper"],views)))
        else:
            gas = models.pop("gas")
            results[name] = {k:list(compare(gas,v)) for k,v in models.items()}
    out.with_name("odds.json").write_text(json.dumps(dict(sources=records,results=results),
        allow_nan=False,default=lambda x:x.item()))
    out.write_text(json.dumps(dict(summary="Same reference states on two grids. Check all eligible runs and the common subset separately. Original agreement failures remain.")))


if __name__=="__main__":
    run(*sys.argv[1:])
