"""Second ExoGibbs equilibration for carbon oxides before sulfur conversion."""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from budget import Source, chemsetup, GAS, equilibrium, EquilibriumOptions, NAMES
from carbon import Sulfur
from conserve import Budget, UNITS, Results, fit_case, observation
from passbands import U
from trial import digest
from methods.isomolar_subset.subset import isomolar_subset

assert digest(U/"depot/methods/isomolar_subset/subset.py")=="17c3b820b6e2c5a9bd493d98c721d5fc9bedc80284239474179b8485790cef1e"
ACTIVE = ["CO","CO2","H2","H2O"]
IDX = [NAMES.index(k) for k in ACTIVE]


class Cooling(Source):
    def __init__(self,carbon,floor=700.,sulfur=1.):
        self.floor = float(floor)
        super().__init__(carbon,sulfur)
        sub = isomolar_subset(chemsetup(silent=True),[GAS[k] for k in ACTIVE])
        nu = jnp.array([-1.,1.,1.,-1.])
        np.testing.assert_array_equal(sub.formula_matrix@nu,0.)

        @jax.jit
        def adjust(x,t,pressure):
            a = sub.formula_matrix
            opts = EquilibriumOptions(max_iter=1200,epsilon_crit=1.e-12)
            q,diag = equilibrium(sub,t,pressure,a@x,options=opts,return_diagnostics=True)
            affinity = nu@(sub.hvector_func(t)+q.ln_n)
            return q.n,diag["converged"],affinity
        self.adjust = adjust

    @lru_cache(maxsize=512)
    def state(self,z,co,temp,pressure,fraction):
        x,mu = super().state(z,co,temp,pressure)
        t = self.floor+fraction*(temp-self.floor)
        assert self.floor-1.e-8<=t<=temp+1.e-8
        n,ok,aff = self.adjust(x[IDX],float(t),float(pressure))
        if not ok or not abs(aff)<1.e-7:
            raise ValueError(("Restricted equilibrium",z,co,temp,pressure,fraction,ok,aff))
        y = x.copy()
        y[IDX] = n
        assert max(abs(self.formula@(y-x)))<1.e-10 and abs(y.sum()-1.)<1.e-10
        return y,mu


@dataclass(frozen=True)
class Fit(Budget):
    extent: float = 0.

    def parameters(self,p,obs):
        old = p[20:22].copy()
        p,free,lo,hi = super().parameters(p,obs)
        p[20:22] = old
        if self.extent:
            assert 0.<self.extent<=1. and 22 in free
            p[22] = np.log10(self.extent)
            free = free[free!=22]
        return p,np.r_[free,27],np.r_[lo,0.],np.r_[hi,1.]


def check(out):
    src = Cooling("CH4")
    cool = Cooling("CH4",480.)
    records = []
    for job in ("uMixCH","uMixCO"):
        data = json.loads((U/job/"scores.json").read_text())
        for k,d in data.items():
            args = d["p"][23:27]
            x,mu = Source.state(src,*args)
            y,m = src.state(*args,1.)
            assert m==mu
            a,_,t,p = args
            r,_ = src.state(*args,.25)
            n,ok,aff = src.adjust(x[IDX],700.+.25*(t-700.),float(p)*.001)
            assert ok and abs(aff)<1.e-7
            diff = [max(abs(x-y)),max(abs(n-r[IDX])),max(abs(src.formula@(r-x)))]
            for fraction in (0.,1.):
                y1,_ = src.state(*args,fraction)
                y2,_ = cool.state(*args,(700.+fraction*(t-700.)-480.)/(t-480.))
                diff.append(max(abs(y1-y2)))
            y3,_ = cool.state(*args,0.)
            diff.append(max(abs(src.formula@(x-y3))))
            assert max(diff)<1.e-9
            records.append(list(map(float,diff)))
    errors = np.max(records,axis=0)
    print(len(records),"equal T, pressure change, conservation, 700 K, upper, cool",errors,flush=True)
    out.with_name("limits.json").write_text(json.dumps(dict(n=len(records),errors=errors.tolist())))


def fit(out,carbon,levels,temps,labels="frontCS",multi="0",view="noiseMix-full",limit="700",sulfur="1"):
    engine = Sulfur()
    obs = observation(view)
    result = Results()
    records = {}
    ix = [int(np.argmin(abs(np.log10(engine.pressure)+i))) for i in (6,4,3,1)]
    baseline = json.loads((U/"uMixCH/scores.json").read_text())
    for t in map(int,temps.split(",")):
        assert t<=700
        base = float(t if limit=='local' else limit)
        assert t<=base<=700.
        src = Cooling(carbon,base,float(sulfur))
        tables = engine.load(t)
        for level in levels.split(","):
            for label in labels.split(","):
                fixed = level.startswith("Z")
                source = float(level.lstrip("Z"))
                tag,_,amount = label.partition("@")
                amount,_,cut = amount.partition("p")
                src.cs_boundary = float(cut)*1.e-6 if cut else None
                if cut:
                    assert amount
                assert tag in ("front","frontCS")
                if amount:
                    assert carbon=="CH4" and tag=="frontCS"
                model = Fit(star=3400,inventory=src,profile="front",fixed_z=fixed,
                            extent=float(amount or 0.),
                            constraint="limited",trace="CS2" if tag=="frontCS" else "")
                seeds = []
                for i in range(1+int(multi)):
                    key = "noiseMix-full"+("Z" if fixed else "")+"1-frontCS_580"
                    p = np.r_[baseline[key]["p"],.33]
                    p[25] = np.clip(p[25]+150.*np.log10(source),1070.,1880.)
                    p[26] = source
                    if carbon=="CO":
                        p[22] = -2.4
                    if i:
                        p[20:22] = -1.4,-4.3
                        p[24],p[25],p[27] = .28,1710.,.65
                        if not fixed:
                            p[23] = 1.3
                    seeds.append(p)
                key = f"{view}{level}-{label}_{t}"
                if t==580 and level=="1" and carbon=="CH4" and label=="frontCS" and float(sulfur)==1.:
                    old = "noiseMix-full1-frontCS_580"
                    same = np.r_[baseline[old]["p"],1.]
                    with np.load(U/"uMixCH/fits.npz") as ref:
                        delta = model.forward(engine,tables,t)(same)-ref[old+"_y"]
                    print("Same source maximum ppm",max(abs(delta)),flush=True)
                    assert max(abs(delta))<1.e-4
                sol,spread = fit_case(key,engine,tables,t,obs,model,seeds,steps=np.r_[UNITS,.3])
                result.add(key,obs,sol,spread)
                p = sol.p
                mixture,bulk = src.profile(engine.pressure,p)
                records[key] = dict(pressure=engine.pressure[ix].tolist(),mu=bulk[0][ix].tolist(),
                    precursor=carbon,sulfur=float(sulfur),second=base+p[27]*(p[25]-base),
                    vmr={k:r[ix].tolist() for k,r in zip(NAMES,mixture)},
                    min_h2=float(bulk[1].min()))
                out.with_name("sources.json").write_text(json.dumps(records))
        del tables
    result.save("Carbon oxides equilibrated separately after a frozen source. Element-conserving limits only.")


if __name__=="__main__":
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    if len(sys.argv)==1:
        check(out)
        out.write_text(json.dumps(dict(summary="Checked ExoGibbs restricted equilibrium at the original quench temperature, pressure invariance and atom preservation.")))
    else:
        fit(out,*sys.argv[1:])
