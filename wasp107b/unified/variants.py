"""Alternative continuum priors, stellar coverage and shared model variants."""
from dataclasses import dataclass
from functools import lru_cache
import sys
import numpy as np

from model import GASES, START
from passbands import Sample, DEGREE
from proposals import Materials
from search import observation
from solve import Results, Hypothesis, fit_case, best
from transport import continuum


@dataclass(frozen=True)
class Case(Hypothesis):
    constraint: str = "free"
    settle_haze: bool = False
    methane: float = 0.

    def parameters(self,p,obs):
        p,free,lo,hi = super().parameters(p,obs)
        if self.star:
            if self.constraint in ("limited","disk","literature"):
                lo[15:20] = -.05 if self.constraint=="limited" else 0.
                hi[15:20] = .05
            if self.constraint=="literature":
                p[18] = .0474
                free = free[free!=18]
            if self.constraint=="soss":
                p[15:20] = 0.
                free = free[(free<15)|(free>19)|(free==18)]
        if self.settle_haze:
            free = np.r_[free,13]
        else:
            p[13] = 0.
        if self.methane:
            p[6] = self.methane
            free = free[free!=6]
        return p,free,lo,hi


def ridge(k,w,s,scale):
    # Independent Gaussian coefficients for the same external continuum bases.
    x = continuum(w,DEGREE[k])
    return np.diag(s*s)+scale**2*(x@x.T)


@lru_cache
def sample(view):
    if view.startswith("prior"):
        scale = float(view[5:])
        return Sample(level="none",covariance=lambda k,w,s:ridge(k,w,s,scale))
    camera = view if view in ("Pegasus","tshirt") else ""
    miri = view if view in ("CASCADe","TEATRO","Eureka") else ""
    if camera or miri:
        return Sample(level="poly",camera=camera,miri=miri)
    if view=="pAll":
        return Sample(level="poly",mode="all")
    if view=="pClean":
        return Sample(level="poly",cut="noHe",omit={"SOSS":[(.92,.96),(1.76,1.86)]})
    if view=="pShort":
        return Sample(level="poly",cut="core")
    return observation(view)


def trials(section):
    if section=="coverage":
        for v in ("native","poly"):
            for control in ("limited","disk","literature","soss"):
                yield v+control,v,Case(star=3400,constraint=control)
        for a in (150,300,600):
            v = "prior"+str(a)
            for control in ("limited","free"):
                yield v+control,v,Case(star=3400,constraint=control)
    elif section=="activity":
        for v in ("pAll","pMeans","pSing","inner","pFull","pClean","pShort","pBroad",
                  "tshirt","Pegasus","CASCADe","TEATRO","Eureka"):
            yield v,v,Case(star=3400)
    elif section=="thermal":
        for v in ("poly","native"):
            for temp in (0,3400):
                yield v+str(temp),v,Case(star=temp)
    elif section=="haze":
        for v in ("poly","native"):
            for temp in (0,3400):
                for flag in ("grey","settle_haze"):
                    yield v+str(temp)+flag,v,Case(star=temp,**{flag:True})
    elif section.startswith("dust"):
        v = section[4:] or "native"
        for name in ("MgSiO3","Mg2SiO4","Fe","Al2O3","SiO2"):
            for i,r in enumerate(np.logspace(-1.5,0.,4)):
                yield name+"r"+str(i),v,Case(star=3400,grain=name,radius=r)
    else:
        raise ValueError(section)


def run(section,temps,grid="Grid",multi="0"):
    engine = Materials(jobs=tuple("u"+band+grid for band in ("Mid","Short","Long")))
    result = Results()
    for t in map(int,temps.split(",")):
        tables = engine.load(t)
        for name,view,hyp in trials(section):
            obs = sample(view)
            z = "native" if view=="native" else "poly"
            q = best("uStars",z+str(hyp.star)) if hyp.star else best("uBase",z)
            p = q.p.copy()
            p[3:10] = np.maximum(p[3:10],-8.)
            p[20:23] = [-7.,.1,-6.]
            if hyp.settle_haze:
                p[13] = .5
            second = np.r_[START,np.zeros(5),-5.,.5,-5.]
            seeds = [p,second] if int(multi) else [p]
            key = f"{name}_{t}"
            sol,spread = fit_case(key,engine,tables,t,obs,hyp,seeds)
            result.add(key,obs,sol,spread)
        del tables
    result.save("Profile refits across stellar, atmospheric or calibration alternatives. Compare identical samples only.")


if __name__=="__main__":
    run(*sys.argv[1:])
