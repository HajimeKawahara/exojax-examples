"""Controlled comparisons in a single atmosphere. Refit identical samples."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import sys

import jax.numpy as jnp
import numpy as np

from carbon import Sulfur
from model import START
from refits import PUBLISHED
from retrieval import factors
from solve import Results, best, contamination, fit_case
from sulfur import select, scenario
from variants import Case


@dataclass(frozen=True)
class Family(Case):
    published: str = ""
    pair: bool = False
    cap: float = 0.
    co_cap: float = 0.

    def parameters(self,p,obs):
        p,free,lo,hi = super().parameters(p,obs)
        if self.published:
            p[3:10] = PUBLISHED[self.published][1:]
            free = free[(free<3)|(free>9)]
        if self.pair:
            assert not (self.grain or self.settle)
            # Reuse the unused condensate coordinates for log SO and PH3.
            free = np.r_[free,20,21]
            p[20:22] = [-5.,-6.]
            lo[20:22],hi[20:22] = -12.,[-3.,-4.66]
        if self.co_cap:
            hi[5] = self.co_cap
        if self.cap:
            hi[22] = self.cap
        return p,free,lo,hi

    def forward(self,engine,tables,t,profile=None):
        if not self.pair:
            return super().forward(engine,tables,t,profile)
        names = ["SO","PH3"]+([self.trace] if self.trace else [])
        lines,mass = engine.traces(t,names)
        f = engine.uniform if profile is None else profile
        @lru_cache(maxsize=2)
        def area(planet):
            p = np.asarray(planet)
            abund = jnp.broadcast_to(10.**p[15:,None],(len(names),len(engine.pressure)))
            return np.asarray(engine.model(p[:15],f,tables,(lines,abund,mass)))
        def model(p):
            y = area((*p[:15],*p[20:20+len(names)]))
            return y*contamination(p,self.star) if self.star else y
        return model


def hypothesis(engine,key,star):
    label,*changes = key.split("+")
    model,profile = scenario(engine.pressure,label,star)
    options = vars(model).copy()
    for opt in changes:
        if opt.startswith("no"):
            options["remove"] = opt[2:]
        elif opt.startswith("ppb"):
            options["methane"] = np.log10(float(opt[3:]))-9.
        elif opt.startswith("fix"):
            options["methane"] = PUBLISHED[opt[3:]][4]
        elif opt in PUBLISHED:
            options["published"] = opt
        elif opt in ("limited","soss","disk","literature"):
            options["constraint"] = opt
        elif opt in ("grey","pair","settle","settle_haze"):
            options[opt] = True
        elif opt=="ceiling":
            options["cap"] = -7.
        elif opt.startswith("loss"):
            profile = jnp.asarray(factors(engine.pressure,"SO2","step",float(opt[4:])*1.e-6))
        else:
            raise ValueError(opt)
    return Family(**options),profile


def observation(view):
    if view.startswith("noise"):
        from errors import selected
        return selected(view[5:])
    return select(view)


def run(views,labels,temps,star="3400",multi="0",anchor="uCSsamp",grid="Grid"):
    result = Results()
    options = {} if grid=="Grid" else dict(jobs=tuple("u"+b+grid for b in ("Mid","Short","Long")),grid="uCarbon"+grid)
    engine = Sulfur(**options)
    for t in map(int,temps.split(",")):
        tables = engine.load(t)
        for view,tag in product(views.split(","),labels.split(",")):
            obs = observation(view)
            hypo,profile = hypothesis(engine,tag,int(star))
            key = f"{view}{tag}_{t}"
            p = np.r_[START,np.zeros(5),-7.,0.,-6.]
            if "-" not in view and not view.startswith(("gap","omit")) and anchor!="-":
                source = view if view in ("pMeans","pSing","pFull","inner") else "poly"
                p = best(anchor,source+("CS2" if hypo.trace else "plain")).p.copy()
            p[3:10] = np.maximum(p[3:10],-8.)
            p[20:22] = [-6.,.3]
            other = np.r_[START,np.full(5,.02),-4.,1.,-4.5]
            other[3:10] = [-2.4,-4.,-2.2,-6.2,-4.5,-5.,-5.]
            seeds = [p,other] if int(multi) else [p]
            fit,spread = fit_case(key,engine,tables,t,obs,hypo,seeds,profile)
            result.add(key,obs,fit,spread)
        del tables
    result.save("Profiled shared-atmosphere sensitivity. Compare only fits to the same sampling and covariance.")


if __name__=="__main__":
    run(*sys.argv[1:])
