"""Build the quiet-star sets for the three CO profiles from existing runs."""
from functools import lru_cache

import numpy as np

from co_cases import cases
from co_risk import MODELS, read, U, supported, contamination


@lru_cache
def originals():
    sides = [read("uCO"+k+"Time","choices") for k in ("Top","Bottom")]
    assert set(sides[0]["B"])==set(sides[1]["B"])
    planets = read("uCOPressure","scores")
    with np.load(U/"uCOPressure/fits.npz") as f:
        def group(labels):
            d = {}
            for name in labels:
                k = name.split("/")[1]
                p = np.array(planets[k]["p"])
                d[name] = f[k+"_y"]/contamination(p,3400)
            assert len(d)==3
            return d
        return [group(v) for v in (sides[0]["A"],sides[1]["A"],sides[0]["B"])]


@lru_cache
def draws(i,seed):
    prefix = ["uGradientUpper","uGradientDeep","uInst"][i]
    src = prefix+seed+"Ref"
    r = read(src,"reference")
    assert r["model"]==MODELS[i]
    j = r["labels"].index("full/joint" if i==2 else "CO/full")
    assert supported([r[k][j] for k in ("log_z","ess","peak","error")])
    with np.load(U/src/"draws.npz") as f:
        w,y = np.exp(f["lw"][:,j]),f["y"]
        np.testing.assert_allclose([w.sum(),1./(w@w),w.max()],[1.,r["ess"][j],r["peak"][j]])
        order = np.argsort(-w)
        return src,order,w[order].cumsum(),y


def families(seeds,mass,fixed):
    sets = [d.copy() for d in originals()]
    for i,d in enumerate(sets):
        for seed in seeds:
            src,order,c,y = draws(i,seed)
            for k in order[:1+np.searchsorted(c,mass)]:
                d[src+"/"+str(k)] = y[k]
    if fixed:
        for key,r,(m,_) in cases(fixed):
            if r["admit"]:
                sets[MODELS.index(r["profile"])][key] = m
    return sets
