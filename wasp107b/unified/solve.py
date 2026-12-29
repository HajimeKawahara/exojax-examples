"""Bounded, profile least-squares fits to one reduction per visit."""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import time

import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from exojax.atm.amclouds import mixing_ratio_cloud_profile
from model import HIGH, LOW, SCALE, START, GASES
from passbands import VISITS, ROOT, U, Sample, layout
from retrieval import Fit

# The first 15 entries have the same meanings as in gpu/model.py.
# Next are the five signed disk-minus-chord fractions and a condensate.
STEP = np.r_[SCALE, np.full(5,.04), 1., .5, 1.]
LOWER = np.r_[LOW, np.full(5,-.15), -13., 0., -12.]
UPPER = np.r_[HIGH, np.full(5,.15), -2.5, 3., -3.]


def start(t):
    with np.load(ROOT/"jointGrid/fits.npz") as f:
        anchor = min(range(430,681,50),key=lambda v:abs(v-t))
        p = f[f"columns_uniform_{anchor}_p"].copy()
    p[1] = t
    p[3:10] = np.maximum(p[3:10],-8.)
    return np.r_[p,np.zeros(5),-7.,0.,-6.]


@lru_cache
def activity(temp):
    star = dict(np.load(U/"uIP/stellar.npz"))
    groups,wave = layout()
    np.testing.assert_array_equal(wave,star["wave"])
    index = np.full(len(wave),-1)
    for k,ix in groups.items():
        visit = "G395H" if k=="Sing" else k.removesuffix("tshirt").removesuffix("Pegasus")
        index[ix] = VISITS.index(visit if visit in VISITS else "MIRI")
    assert index.min()>=0
    return index,star["ratios"][:,list(star["temp"]).index(temp)]-1.


def contamination(p,temp):
    ix,c = activity(temp)
    frac = p[15:20][ix]
    return (1.-np.minimum(frac,0.)*c)/(1.+np.maximum(frac,0.)*c)


@dataclass(frozen=True)
class Hypothesis:
    star: int = 0
    grain: str = ""
    radius: float = .1
    settle: bool = False
    grey: bool = False
    remove: str = ""
    trace: str = ""
    base: float = 1.

    def parameters(self,p,obs):
        p = p.copy()
        low,high = LOWER.copy(),UPPER.copy()
        free = [0,*range(2,12)]
        if not self.grey:
            free.append(14)
        else:
            p[14] = 0.
        if self.remove:
            j = 3+GASES.index(self.remove)
            free.remove(j)
            p[j] = -30.
        if self.star:
            for k in obs.obs:
                j = 15+VISITS.index(k)
                free.append(j)
                high[j] = .10 if self.star<=3400 else .20
                low[j] = -high[j]
        else:
            p[15:20] = 0.
        if self.grain:
            free.append(20)
            if self.settle:
                free.append(21)
        else:
            p[20] = -30.
        if not self.settle:
            p[21] = 0.
        if self.trace:
            free.append(22)
        else:
            p[22] = -30.
        return p,np.array(free),low,high

    def forward(self,engine,tables,t,profile=None):
        grains = engine.grains(((self.grain,self.radius),)) if self.grain else None
        f = engine.uniform if profile is None else profile
        if self.trace:
            lines,mass = engine.traces(t,[self.trace])
        @lru_cache(maxsize=2)
        def evaluate(physical):
            p = np.asarray(physical)
            dust,extra = None,None
            if grains is not None:
                loading = mixing_ratio_cloud_profile(engine.pressure,self.base,p[16],10.**p[15])
                dust = grains,(loading,)
            if self.trace:
                extra = (lines,jnp.full((1,len(engine.pressure)),10.**p[17]),mass)
            return np.asarray(engine.model(p[:15],f,tables,extra,dust))

        def predict(p):
            y = evaluate((*p[:15],*p[20:23]))
            return y*contamination(p,self.star) if self.star else y
        return predict


def optimize(obs,fn,p0,free,lo=LOWER,hi=UPPER,steps=STEP,label="",maxeval=100,tol=2.e-7):
    clock = time.monotonic()
    x = p0.copy()
    scale = steps[free]
    # A zero step at a bound can produce a near-zero initial trust radius.
    pad = np.minimum(.002*scale,.05*(hi[free]-lo[free]))
    x[free] = np.clip(x[free],lo[free]+pad,hi[free]-pad)
    def state(z):
        p = x.copy()
        p[free] += z*scale
        return p
    def objective(z):
        p = state(z)
        prior = (p[10:12]-START[10:12])/SCALE[10:12]
        excess = max(np.sum(10.**p[3:10])-.75,0.)
        y = obs.residual(fn(p)) if excess<.10 else np.full(len(obs.data),1.e3*excess)
        return np.r_[y,prior,1.e4*excess]
    bounds = (lo[free]-x[free])/scale,(hi[free]-x[free])/scale
    result = least_squares(objective,np.zeros(len(free)),bounds=bounds,max_nfev=maxeval,
                           ftol=tol,xtol=tol,gtol=tol)
    p = state(result.x)
    y = fn(p)
    chi = np.sum(result.fun[:-3]**2)
    assert np.isfinite(y).all() and np.sum(10.**p[3:10])<.751
    s = Fit(p,y,free,result.jac/scale,float(chi),float(2.*result.cost-chi),
            result.nfev,result.optimality,result.status)
    print(label,round(s.cost,3),s.nfev,s.status,"seconds",round(time.monotonic()-clock,2),flush=True)
    return s


class Results:
    def __init__(self):
        self.out = Path(os.environ["MCEG_RESULT"])
        self.scores,self.solutions = {},{}

    def add(self,key,obs,s,spread=None):
        self.scores[key] = dict(cost=s.cost,chi=obs.costs(s.y),p=s.p.tolist(),
                free=s.free.tolist(),status=int(s.status),optimality=float(s.optimality),spread=spread,
                offsets={k:v.tolist() for k,v in obs.offsets(s.y).items()})
        self.solutions[key] = s
        self.out.with_name("scores.json").write_text(json.dumps(self.scores))

    def save(self,summary):
        values,metrics = {},{}
        for family in sorted({k.rsplit("_",1)[0] for k in self.solutions}):
            rows = {k:s for k,s in self.solutions.items() if k.rsplit("_",1)[0]==family}
            best = min(rows,key=lambda k:rows[k].cost)
            values[family+"_best"] = best
            for k,s in rows.items():
                values[k+"_y"] = s.y
                if k==best:
                    s.pack(values,k)
            metrics[family] = dict(value=self.scores[best]["cost"],unit="deviance")
        np.savez(self.out.with_name("fits.npz"),**values)
        self.out.write_text(json.dumps(dict(summary=summary,metrics=metrics)))


def best(job,family):
    with np.load(U/job/"fits.npz") as f:
        return Fit.read(f,str(f[family+"_best"]))


def fit_case(label,engine,tables,t,obs,hyp,seeds,profile=None,**kwargs):
    fn = hyp.forward(engine,tables,t,profile)
    fits = []
    for i,p in enumerate(seeds):
        p,free,low,high = hyp.parameters(p,obs)
        p[1],p[12] = t,engine.slope
        sol = optimize(obs,fn,p,free,low,high,label=label+"."+str(i),**kwargs)
        if not sol.status or sol.optimality>5.:
            retry = optimize(obs,fn,sol.p,free,low,high,label=label+".retry",
                             **(kwargs|dict(maxeval=180,tol=1.e-8)))
            if retry.cost<=sol.cost+1.e-5:
                sol = retry
        fits.append(sol)
    solution = min(fits,key=lambda a:a.cost)
    return solution,float(np.ptp([s.cost for s in fits])) if len(fits)>1 else None
