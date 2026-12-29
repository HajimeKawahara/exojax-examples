"""Nonlinear challenges to the shared SO2 profile and candidate blended features."""
from functools import lru_cache
import sys
import jax.numpy as jnp
import numpy as np

from model import START
from passbands import Sample, VISITS, WINDOWS
from proposals import Materials
from retrieval import factors
from solve import Results, best, fit_case
from variants import Case, sample


@lru_cache
def select(view):
    if view.startswith("omit"):
        k = view[4:]
        return Sample(subset=[v for v in VISITS if v!=k],level="poly")
    if view.startswith("gap"):
        k = view[3:]
        limits = {"six":[(6.30,6.85)],"seven":[(7.15,7.6)],"sulfur":[(6.30,7.6)],
                  "edge":[(10.5,20.)],"dioxide":[(7.15,7.6),(8.4,9.)]}
        if k in ("four","double"):
            cuts = {v:[(4.52,4.82)] for v in ("G395H","F444W")}
            if k=="double":
                cuts["MIRI"] = limits["six"]
        else:
            assert k in limits or k=="previous"
            cuts = {"MIRI":limits[k]} if k in limits else WINDOWS
        return Sample(level="poly",omit=cuts)
    return sample(view)


def choices(section):
    if section=="blends":
        for q in ("plain","CS2","SO","PH3","OCS","HCN","C2H2","C2H6","C2H4","H2CO","CH3OH"):
            yield "poly",q
    elif section=="pressure":
        for q in ("D3","D4","D5","U3","U4","U5","D3CS2","D4CS2","U5CS2"):
            yield "poly",q
    elif section=="independent":
        for v in ("omitMIRI","omitG395H","gapsix","gapseven","gapsulfur","gapedge"):
            for q in ("plain","CS2"):
                yield v,q
    elif section=="sampling":
        for v in ("pMeans","pSing","poly","pFull","inner"):
            for q in ("plain","CS2"):
                yield v,q
    elif section=="alternates":
        for v in ("Eureka","TEATRO","CASCADe","pBroad","prior300"):
            for q in ("plain","CS2"):
                yield v,q
    elif section=="particles":
        for v in ("native","poly"):
            for q in ("silica","enstatite","forsterite","settle","silicaCS2","forsteriteCS2"):
                yield v,q
    else:
        for key in section.split(","):
            yield key.split("/")


def scenario(pressure,tag,star=3400):
    profile = None
    if tag.startswith(("D","U")):
        f = factors(pressure,"SO2","step",10.**-int(tag[1]))
        if tag[0]=="U":
            f[4] = 1.01-f[4]
        profile = jnp.asarray(f)
        tag = tag[2:]
    opt = {"star":star}
    for label,name,r in (("silica","SiO2",.1),("enstatite","MgSiO3",.1),
                         ("forsterite","Mg2SiO4",10.**-1.5)):
        if tag.startswith(label):
            opt.update(grain=name,radius=r)
            tag = tag[len(label):]
    if tag.startswith("settle"):
        opt.update(settle_haze=True)
        tag = tag[6:]
    if tag and tag!="plain":
        opt.update(trace=tag)
    return Case(**opt),profile


def run(section,grid="450,510,580",star="3400",multi="0",carbon=""):
    star = int(star)
    if carbon:
        from carbon import Sulfur
        engine = Sulfur(minor=carbon!="main")
    else:
        engine = Materials()
    result = Results()
    for t in map(int,grid.split(",")):
        tables = engine.load(t)
        for view,tag in choices(section):
            obs = select(view)
            hyp,profile = scenario(engine.pressure,tag,star)
            key = f"{view}{tag}_{t}"
            family = "native" if view=="native" else "poly"
            if view.startswith(("omit","gap")):
                p = np.r_[START,np.zeros(5),-7.,0.,-6.]
            else:
                p = (best("uStars",family+str(star)) if star else best("uBase",family)).p.copy()
            p[3:10] = np.maximum(p[3:10],-8.)
            p[20:23] = [-6.,0.,-6.]
            if hyp.settle_haze:
                p[13] = .5
            second = p.copy()
            second[3:10] = [-2.5,-4.,-2.,-6.,-4.8,-5.5,-5.]
            second[20:23] = [-4.,.3,-4.]
            seeds = [p,second] if int(multi) else [p]
            sol,spread = fit_case(key,engine,tables,t,obs,hyp,seeds,profile)
            result.add(key,obs,sol,spread)
        del tables
    result.save("Nonlinear fixed-temperature refits with a competing chemical or condensate hypothesis. One spectrum per visit.")


if __name__=="__main__":
    run(*sys.argv[1:])
