"""Test the quiet CO rules against changing stellar mixtures on the fixed fits."""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from co_cases import cases
from co_family import MODELS, cuts, pair
from co_risk import calibrate, wins, U, read
from repeat import project, view
from robust import design, support


def challenge(key,groups):
    ref = read("uCOFamily","plans")[key]
    with np.load(U/"uCOFamily/weights.npz") as f:
        w = f[key]
    n = ref["visits"]
    a,b = np.array([[s["first"],s["second"]] for s in ref["pairs"].values()]).T
    rule = calibrate(3,a,b,n**-.5)
    np.testing.assert_allclose(rule.first,ref["limits"]["first"])
    ix,v,_ = view(key.split("/")[0],"Mix-full")
    c = w@v.cov@w.T
    np.testing.assert_allclose(c,ref["cov"],atol=1.e-7)
    if v.project is None:
        ix = ix[v.mask]
    else:
        w = w@v.project
    with np.load(U/"uIP/stellar.npz") as f:
        z = 1.+.05*(f["ratios"][ix]-1.)
        np.testing.assert_allclose(z[:,list(f["temp"]).index(4400)],1.)
    results = {}
    for side,d in enumerate(groups):
        labels,values = [],[]
        for name,y in d.items():
            for j,(a,b) in enumerate(combinations(range(3),2)):
                if side not in (a,b):
                    continue
                sign = 1. if side==b else -1.
                s = support(sign*w[j]*y[ix],z,z)
                witness = y[ix]*z[:,s.chord]/(z@s.disk)
                np.testing.assert_allclose(w[j]@witness,sign*s.value,atol=1.e-7)
                labels.append(dict(name=name,disk=s.disk,chord=int(s.chord),pair=j))
                values.append(w@witness)
        p = wins(np.array(values),c,rule,n)
        right,wrong = p[:,side],np.delete(p,side,axis=1).sum(1)
        results[MODELS[side]] = dict(power=right.min(),error=wrong.max(),
            low=labels[right.argmin()],high=labels[wrong.argmax()])
    return results


def run(steps,*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    rows = list(cases(jobs))
    fixed = read("uCOFixedContrast","point")["tests"]
    local = read("uCOFixedContrastLocal","local")["tests"]
    rng = np.random.default_rng(6981)
    data,weights = {},{}
    for check,line in (("admit",False),("ordinary",False),("admit",True),("ordinary",True)):
        sets = {k:{} for k in MODELS}
        for k,r,(y,_) in rows:
            if not r["admit"] or not r[check]:
                continue
            if line and min(fixed[k]["max_tail"],local[k.split("/")[0]+"/"+k]["tail"])<=.05:
                continue
            sets[r["profile"]][k] = y
        groups = [v for v in sets.values() if v]
        assert len(groups)==(2 if line else 3)
        for tag in ("native","means"):
            key = tag+"/"+check+("64" if line else "")
            ref = dict(count=list(map(len,groups)),pairs={})
            if line:
                y = np.column_stack([q for d in groups for q in d.values()])
                split = len(groups[0])
                z,v,x,op,bank = project(y,split,tag,"Mix-full",[])
                ids = np.split(np.arange(y.shape[1]),[split])
                ref["quiet"],_ = pair(z,groups,ids,v,x,op,bank)
            else:
                assert ref["count"]==read("uCOFamily","plans")[key]["count"]
                ref["witnesses"] = challenge(key,groups)
            for i,j in combinations(range(len(groups)),2):
                y = np.column_stack([q for k in (i,j) for q in groups[k].values()])
                plan,h = design(tag,"Mix-full",y,len(groups[i]),int(steps),rng)
                assert h is not None and max(plan["sd"].values())<=1.+1.e-7
                key_pair = MODELS[i+int(line)]+"-"+MODELS[j+int(line)]
                ref["pairs"][key_pair] = plan
                weights[key+"/"+key_pair] = h
                print(key,key_pair,plan["lower"],plan["upper"],flush=True)
            if line:
                need = ((norm.isf(.01)+norm.ppf(.81))/plan["lower"])**2
                ref.update(visits=int(np.ceil(need)),shared=plan["reference"]["counts"]["0.01"])
                assert ref["visits"]==plan["reference"]["n"]
            else:
                lo,hi = np.array([[v["min_A"],v["max_B"]] for v in ref["pairs"].values()]).T
                n,limits = cuts(lo,hi)
                shared = int(np.ceil(.99*n/(1.-.01*n))) if n<100 else None
                ref.update(visits=n,shared=shared,limits=limits._asdict())
            data[key]=ref
            out.with_name("plans.json").write_text(json.dumps(data,default=lambda x:x.tolist(),allow_nan=False))
            np.savez(out.with_name("weights.npz"),**weights)
    out.write_text(json.dumps(dict(summary="Feasible stellar failures of quiet cuts and sufficient counts with stellar mixtures. Two classes remain after the 64 contrasts. Nominal channel colors and free detector slopes.")))


if __name__=="__main__":
    run(*sys.argv[1:])
