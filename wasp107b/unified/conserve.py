"""Tie sulfur species to a common inventory using an illustrative frozen source."""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np

from budget import Source, NAMES
from carbon import Sulfur
from family import Family, observation
from solve import STEP, Results, best, contamination, fit_case
from strata import CAP

UNITS = np.r_[STEP,.4,.18,250.,1.]


@dataclass(frozen=True)
class Budget(Family):
    inventory: object = None
    profile: str = "deep"
    fixed_z: bool = False

    def parameters(self,p,obs):
        p,free,lo,hi = super().parameters(p,obs)
        if len(p)>23:
            free = np.r_[free[(free<3)|(free>9)],24,25]
            p[3:10] = -30.
            lo = np.r_[lo,0.,.10,1000.,.01]
            hi = np.r_[hi,2.2,.98,2000.,100.]
            if self.fixed_z:
                p[23] = np.log10(43.)
            else:
                free = np.r_[free,23]
        else:
            free = free[free!=7]
            p[7] = -30.
            hi[3:10] = CAP[:7]
        # Coordinates 20, 21, 22 are log deep conversion, log transition
        # pressure and log fraction of available reactants used for CS2.
        lo[[20,21,22]],hi[[20,21,22]] = [-8.,-6.5,-10.],[-.0001,-2.,-.0001]
        if self.profile=="frozen":
            p[20:22] = -30.
        else:
            p[20] = -.25 if self.profile!="mixed" else -1.7
            free = np.r_[free,20]
            p[21] = -30. if self.profile=="mixed" else np.log10(285.e-6)
            if self.profile=="front":
                free = np.r_[free,21]
        return p,free,lo,hi

    def forward(self,engine,tables,t,profile=None):
        lines,mass = engine.traces(t,["CS2"])
        @lru_cache(maxsize=2)
        def model(physical):
            p = np.asarray(physical)
            q = p[:15].copy()
            q[3:10] = 0.
            mix,bulk = self.inventory.profile(engine.pressure,p)
            extra = lines,jnp.array(mix[7:8]),mass
            return np.asarray(engine.model(q,jnp.array(mix[:7]),tables,extra,background=bulk))
        def predict(p):
            key = p.copy()
            key[15:20] = 0.
            return model(tuple(key))*contamination(p,self.star)
        return predict

def run(view,levels,labels,temps,multi="0",carbon="CO",grid="Grid"):
    engine = Sulfur() if grid=="Grid" else Sulfur(
        jobs=tuple("u"+b+grid for b in ("Mid","Short","Long")),grid="uCarbon"+grid)
    if view in ("noiseThree-gap-full","noiseThree-peak-full"):
        from sulfur_levels import sample
        obs = sample("full",True,"peak" in view)
        assert len(obs.data)==3365-23
    else:
        obs = observation(view)
    result = Results()
    src = Source(carbon)
    records = {}
    out = Path(os.environ["MCEG_RESULT"])
    ix = [int(np.argmin(abs(np.log10(engine.pressure)+i))) for i in (6,4,3,1)]
    for t in map(int,temps.split(",")):
        tables = engine.load(t)
        for level in levels.split(","):
            for label in labels.split(","):
                head,_,amount = label.partition("@")
                head,_,src.cs_profile = head.partition("~")
                assert not amount or (level=="free" and carbon=="CO")
                methane = 0. if not amount else (-30. if amount=="0" else np.log10(float(amount))-9.)
                products = head.endswith("CS")
                state = head.removesuffix("CS")
                assert state in ("frozen","mixed","deep","front")
                assert state!="frozen" or (level!="free" and not products)
                fixed = level.startswith("Z")
                model = Budget(star=3400,inventory=src,profile=state,fixed_z=fixed,methane=methane,
                          constraint="limited" if view.startswith("noise") else "free",
                          trace="CS2" if products else "")
                seeds = []
                for i in range(1+int(multi)):
                    p = best("uProfile","polyCS2+loss285").p.copy()
                    p[3:10] = np.maximum(p[3:10],-7.)
                    p[9],p[22] = [(-3.45,-2.),(-4.5,-1.)][i]
                    if products and carbon=="CH4":
                        p[6],p[22] = [(-5.75,-.25),(-6.5,-.6)][i]
                    if level!="free":
                        tq = 1450.+150.*np.log10(float(level.lstrip("Z")))
                        p = np.r_[p,[(1.25,.4,tq),(1.7,.18,1800.)][i],float(level.lstrip("Z"))]
                    seeds.append(p)
                key = f"{view}{level}-{label}_{t}"
                sol,spread = fit_case(key,engine,tables,t,obs,model,seeds,steps=UNITS)
                result.add(key,obs,sol,spread)
                mixture,bulk = src.profile(engine.pressure,sol.p)
                if amount:
                    assert sol.p[6]==methane
                    np.testing.assert_allclose(mixture[3]*mixture[9,0]/mixture[9],mixture[3,0],atol=0.)
                records[key] = dict(pressure=engine.pressure[ix].tolist(),mu=bulk[0][ix].tolist(),
                             precursor=carbon,
                             vmr={k:r[ix].tolist() for k,r in zip(NAMES,mixture)},
                             min_h2=float(bulk[1].min()))
                if level=="free":
                    initial = sol.p.copy()
                    initial[[20,22]] = -30.
                    reactants = src.profile(engine.pressure,initial,allow_exchange=False)[0]
                    # Compare atom counts at fixed He, including changes in particle number.
                    delta = mixture*reactants[9]/mixture[9]-reactants
                    error = np.max(abs(src.formula@delta))
                    assert error<1.e-12 and np.min(mixture)>=0.
                    np.testing.assert_allclose(-delta[6],delta[4]+2.*delta[7],atol=1.e-13)
                    consumed = -(delta[2]+delta[1]) if carbon=="CO" else -delta[3]
                    np.testing.assert_allclose(consumed,delta[7],atol=1.e-13)
                    records[key].update(atom_error=error,
                        range_vmr={k:[r.min(),r.max()] for k,r in zip(NAMES,mixture)})
                out.with_name("sources.json").write_text(json.dumps(records))
        del tables
    result.save("Conserved gas inventory. Illustrative redistribution after a single frozen source or a free composition. Only the specified eight absorbers contribute lines.")


if __name__=="__main__":
    run(*sys.argv[1:])
