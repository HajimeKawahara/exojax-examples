"""Pressure profiles and a split-band falsifier for the shared sulfur abundance."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np
from orthramp import factorize, evaluate_amplitude

from carbon import Sulfur
from family import observation, Family
from model import GASES, START, SCALE
from passbands import U, layout
from retrieval import factors
from solve import Results, STEP, best, contamination, fit_case

NAMES = (*GASES,"CS2")
INDEX = [3,4,5,6,7,8,9,22]
# Independent trial ceilings, not a simultaneous elemental inventory.
CAP = [-.8,-1.3,-.8,-1.5,-2.5,-2.,-2.5,-3.]


def pattern(pressure,tag):
    if "~" in tag:
        co,cs = tag.split("~")
        assert co.startswith("CO-") and cs.startswith("CS2-")
        columns = pattern(pressure,co)
        columns[7] = pattern(pressure,cs)[7]
        return columns
    # Preserve the SO2 transition when changing the other profiles.
    f = np.vstack((factors(pressure,"SO2","step",285.e-6),np.ones_like(pressure)))
    if tag in ("base","split"):
        return f
    gas,side,top,knee = tag.split("-")
    i = NAMES.index(gas)
    shape = factors(pressure,"CO","power",float(knee)*1.e-6)[2]
    if side=="upper":
        shape = 1.-shape
    else:
        assert side=="deep"
    contrast = 10.**-float(top)
    f[i] = contrast+(1.-contrast)*shape
    return f


@dataclass(frozen=True)
class Layered(Family):
    label: str = "base"

    def parameters(self,p,obs):
        p,free,low,high = super().parameters(p,obs)
        high[INDEX] = np.minimum(high[INDEX],CAP)
        if self.label=="split":
            # A diagnostic only. Use one CS2 mixing ratio in the long band
            # and a second in both shorter grids.
            p[20] = p[22]
            low[20],high[20] = low[22],high[22]
            free = np.r_[free,20]
        return p,free,low,high

    def forward(self,engine,tables,t,profile=None):
        columns = jnp.asarray(pattern(engine.pressure,self.label) if profile is None else profile)
        lines,mass = engine.traces(t,["CS2"])
        @lru_cache(maxsize=2)
        def spectrum(values):
            p = np.asarray(values)
            extra = lines,10.**p[-1]*columns[7:],mass
            return np.asarray(engine.model(p[:15],columns[:7],tables,extra))
        long = layout()[1]>=5.05
        def apply(p):
            y = spectrum((*p[:15],p[22]))
            if self.label=="split":
                y = np.where(long,y,spectrum((*p[:15],p[20])))
            return y*contamination(p,self.star)
        return apply


def screen(engine,tables,t,src="uPressure",key="polyCS2+loss285"):
    sol = best(src,key)
    p = sol.p
    assert t==p[1] and key.startswith("poly")
    obs = observation("poly")
    lines,mass = engine.traces(t,["CS2"])
    color = contamination(p,3400)
    def calc(q,f):
        profile = jnp.asarray(f)
        trace = lines,10.**q[22]*profile[7:],mass
        return np.asarray(engine.model(q[:15],profile[:7],tables,trace))*color
    np.testing.assert_allclose(calc(p,pattern(engine.pressure,"base")),sol.y,atol=1.e-6,rtol=0.)
    z = np.r_[obs.residual(sol.y),(p[10:12]-START[10:12])/SCALE[10:12]]
    jac = sol.jac[:-1]*STEP[sol.free]
    op = factorize(jac,noise_std=np.ones(len(z)))
    names,responses = [],[]
    for i,side,top,knee in product(range(8),("upper","deep"),(2,4),(3,30,300,3000)):
        tag = f"{NAMES[i]}-{side}-{top}-{knee}"
        f = pattern(engine.pressure,tag)
        j = INDEX[i]
        for abundance in np.unique(np.minimum(CAP[i],p[j]+np.arange(0,top+1,2))):
            q = p.copy()
            q[j] = abundance
            names.append(tag+f"/{abundance:.4f}")
            responses.append(np.r_[obs.white(obs.observe(calc(q,f)-sol.y)),0.,0.])
    r,d = np.asarray(op.apply(z)),np.asarray(op.apply(np.array(responses).T))
    a = evaluate_amplitude(r@d,(d*d).sum(0),fixed=1.,lower=0.,upper=1.)
    amps = np.asarray(a["a_bounded"])
    delta = d*amps
    contrib = (2*r[:,None]-delta)*delta
    np.testing.assert_allclose(contrib.sum(0),a["gain_bounded"],atol=1.e-6)
    return {k:dict(gain=float(a["gain_bounded"][i]),fraction=amps[i],
              fixed=float(a["gain_fixed"][i]),parts={v:contrib[ix,i].sum() for v,ix in obs.rows.items()})
            for i,k in enumerate(names)}


def run(tags,grid="480,510,545",views="poly",multi="0"):
    engine = Sulfur()
    ref = best("uPressure","polyCS2+loss285")
    dest = Path(os.environ["MCEG_RESULT"])
    if tags=="screen":
        result = screen(engine,engine.load(ref.p[1]),ref.p[1])
        dest.with_name("ranking.json").write_text(json.dumps(result))
        dest.write_text(json.dumps(dict(summary="Local pressure and area-mixture response screen at fixed temperature. Refit the promising cases.")))
        return
    report = Results()
    for t in map(int,grid.split(",")):
        tables = engine.load(t)
        for v,tag in product(views.split(","),tags.split(",")):
            obs = observation(v)
            p = ref.p.copy()
            alt = p.copy()
            if tag not in ("base","split"):
                i = NAMES.index(tag.split("-")[0])
                alt[INDEX[i]] = CAP[i]-.2
            else:
                alt[3:10] = [-2.,-3.5,-2.5,-5.8,-4.,-5.,-5.]
                alt[22] = -5.
            cfg = Layered(star=3400,trace="CS2",label=tag,
                          constraint="limited" if v.startswith("noise") else "free")
            key = f"{v}{tag}_{t}"
            sol,spread = fit_case(key,engine,tables,t,obs,cfg,[p,alt] if int(multi) else [p])
            report.add(key,obs,sol,spread)
        del tables
    report.save("Profile comparisons including independent apparent abundances on opposite sides of 5.05 microns. Split models are controls.")


if __name__=="__main__":
    run(*sys.argv[1:])
