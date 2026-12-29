"""Three-way decision on the two prescribed gradients and uniform CO."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import norm

from chord_design import read, design, worst, view, TEMPS, U, VARIANTS
from pairs import required


def choose(rows,noise,rng,rho):
    a,b = np.array([(r["min_A"],r["max_B"]) for r in rows]).T
    sig = np.array([max(r["sd"].values()) for r in rows])
    z = norm.isf(.005)
    e = (a-b)/(sig*required(.005,.905))
    if min(e)**2<=rho:
        return dict(visits=None)
    count = int(np.ceil((1.-rho)/(min(e)**2-rho)))
    sd = sig*np.sqrt(rho+(1.-rho)/count)
    center = (a+b)/2
    # Exclude overlapping wins even when the profiles are far apart.
    low,high = np.minimum(a-z*sd,center),np.maximum(b+z*sd,center)
    right = np.minimum((a-high)/sd,(low-b)/sd)
    wrong = np.minimum((high-b)/sd,(a-low)/sd)
    assert min(right)>=norm.ppf(.905)-1.e-9 and min(wrong)>=z-1.e-9
    tests = {}
    draws = rng.multivariate_normal(np.zeros(3),noise,250000)/sig
    # Score order is low vs uniform, high vs uniform, low vs high.
    for name,sign in (("low",[1,0,1]),("high",[0,1,-1]),("uniform",[-1,-1,0])):
        mask = np.flatnonzero(sign)
        v = (draws*sign)[:,mask]
        p = np.mean(np.all(v>-right[mask],axis=1))
        error = np.mean(np.any(v< -wrong[mask],axis=1))
        power = 1.-sum(norm.sf(right[mask]))
        size = sum(norm.sf(wrong[mask]))
        assert p>power-.005 and error<size+.002
        tests[name] = dict(power=power,size=size,sim_power=p,sim_wrong_edge=error)
    return dict(visits=count,win_A=high.tolist(),win_B=low.tolist(),tests=tests)


def run():
    out = Path(os.environ["MCEG_RESULT"])
    data = dict(np.load(U/"uChordBank/light.npz"))
    labels = read("uChordBank","cases")["labels"]
    colors = dict(np.load(U/"uWeakShift/forecasts.npz"))
    jobs = ["uChordTop","uChordBottom"]
    groups = [read("uCO"+side+"Time","choices") for side in ("Top","Bottom")]
    assert set(groups[0]["B"])==set(groups[1]["B"])
    cases = [k.split("/")[1] for a in groups for k in a["A"]]
    ids = np.array([labels.index(k)+1 for k in cases])
    bank,weights = {},{}
    rng = np.random.default_rng(684690)
    for tag in ("native","means"):
        _,v,_ = view(tag,"Mix-full")
        sub = v.mask if tag=="native" else slice(None)
        def row(k,i):
            x = data[k][i,sub]
            m = x[:,ids]
            return m[:,:,TEMPS.index(4400)],x[:,0],m
        combined = [(row(k,0)[0],colors[k][sub]) for k in VARIANTS]
        combined.extend(row(k,i) for i in (0,1) for k in VARIANTS)
        r,h = design(tag,"Mix-full",None,3,64,rng,combined)
        weights[tag] = h
        a,b = worst(h if tag=="native" else v.project.T@h,{"fine":row("fine",1)},3,cases)
        r.update(data=h@v.data,fine=[a["limit"],b["limit"]])
        rows = [read(j,"plans")[tag]["union"] for j in jobs]+[r]
        w = np.vstack([np.load(U/j/"weights.npz")[tag+"_union"] for j in jobs]+[h])
        cov = w@v.cov@w.T
        np.testing.assert_allclose(np.diag(cov),1.,atol=1.e-7)
        for t in rows:
            assert t["fine"][0]>=t["min_A"] and t["fine"][1]<=t["max_B"]
            np.testing.assert_allclose(list(t["sd"].values()),1.,atol=1.e-7)
        result = dict(direct=r,noise=cov.tolist(),scores=(w@v.data).tolist(),
                      independent=choose(rows,cov,rng,0.),shared=choose(rows,cov,rng,.05))
        print(tag,r["lower"],r["upper"],result["independent"]["visits"],flush=True)
        bank[tag] = result
    np.savez(out.with_name("weights.npz"),**weights)
    out.with_name("plans.json").write_text(json.dumps(bank,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Declare a CO profile only on two wins. Retain an inconclusive outcome and simultaneous guarantees across the three specified alternatives.")))


if __name__=="__main__":
    run()
