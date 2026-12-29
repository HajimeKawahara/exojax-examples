"""Connect native and published measurements through all common reductions."""
import csv
from itertools import permutations
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from common import COMMON, previous, read, U
from odds_table import compare, supported


def run(*jobs,omit="noCH4",table="uTableMethane",summary="uEndOdds"):
    dest = Path(os.environ["MCEG_RESULT"])
    models = previous(omit,table)
    for job in jobs:
        ref = read(job,"reference")
        assert ref["labels"]==COMMON
        group = models[ref["model"]]
        assert job not in group
        group[job] = dict(zip(COMMON,np.stack(
            [ref[k] for k in ("log_z","ess","peak","error")],axis=1)))
    gas,drop = models["gas"],models[omit]
    assert (len(gas),len(drop))==(7,4)
    n,m,s,e = ["Edge-"+k for k in ("native","means","paired/SSS","sing")]
    with (U/summary/"comparisons.csv").open() as f:
        saved = {(r["view"],r["relative_to"]):r for r in csv.DictReader(f) if r["sample"]=="combined"}
    for r in compare(gas,drop,[(n,m),(s,m),(e,s)]):
        old = saved[r["view"],r["relative_to"]]
        for k in ("low","pooled","high"):
            np.testing.assert_allclose(r[k],float(old[k]),atol=1.e-8,rtol=0.)
    direct, = compare(gas,drop,[(e,n)])
    cases = [k for k in COMMON if "shift" not in k]
    assert len(cases)==10
    keep,raw = {},{}
    for model,table in models.items():
        use = [k for k,d in table.items() if all(supported(d[j]) for j in cases)]
        keep[model] = use
        raw[model] = np.array([[table[j][k][0] for k in cases] for j in use])
    result = dict(direct=direct,kept=keep)
    if all(keep.values()):
        a,b = raw["gas"],raw[omit]
        cross = (a[:,None]-b[None,:]).reshape(-1,len(cases))
        pooled = logsumexp(a,axis=0)-logsumexp(b,axis=0)+np.log(len(b)/len(a))
        z = dict(zip(cases,np.vstack((pooled,cross)).T))
        paths = []
        for order in permutations(range(3)):
            key,bits = m,list("EEE")
            step = [None]*3
            for i in order:
                bits[i] = "S"
                target = "Edge-paired/"+"".join(bits)
                step[i] = z[target]-z[key]
                key = target
            assert key==s
            path = np.array([z[m]-z[n],*step,z[e]-z[s]])
            np.testing.assert_allclose(path.sum(0),z[e]-z[n],atol=1.e-8,rtol=0.)
            paths.append(path)
        def interval(v):
            return dict(pooled=v[0],low=v[1:].min(),high=v[1:].max(),
                        stable=min(len(a),len(b))>=2 and np.ptp(v[1:])<.5)
        p = np.stack(paths)
        names = ["bin","depth","covariance","response","extend"]
        result["effects"] = {k:dict(**interval(v),orders=[interval(r) for r in p[:,i]])
                             for i,(k,v) in enumerate(zip(names,p.mean(0)))}
        result["exchange"] = interval(z[s]-z[m])
        result["total"] = interval(z[e]-z[n])
        result["gas"] = {}
        for job in (keep["gas"] if omit=="noCH4" else []):
            ref = read(job,"reference")
            with np.load(U/job/"draws.npz") as t:
                u,lw = t["p"],t["lw"]
            temp,methane = u[:,1],10.**(u[:,6]+6.)
            rows = {}
            for k in (n,m,"Edge-paired/SEE",s,e):
                i = ref["labels"].index(k)
                w = np.exp(lw[:,i])
                np.testing.assert_allclose([w.sum(),1./(w@w)],[1.,ref["ess"][i]],atol=1.e-8,rtol=0.)
                rows[k] = dict(temperature=w@temp,above_0p1=w@(methane>.1),above_1=w@(methane>1.),
                    median=np.quantile(methane,.5,weights=w,method="inverted_cdf"))
            result["gas"][job] = rows
    dest.with_name("path.json").write_text(json.dumps(result,allow_nan=False,default=lambda x:x.item()))
    dest.write_text(json.dumps(dict(summary="Compare every supported native to Sing pairing and the subset supported along all six paths. Preserve the direct result.")))


if __name__=="__main__":
    if sys.argv[1].startswith("no"):
        run(*sys.argv[3:],omit=sys.argv[1],table="uTableAll",summary=sys.argv[2])
    else:
        run(*sys.argv[1:])
