"""One quenched gas mixture, or a free reservoir, with conserved C, H, O and S."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import periodictable as elements
from exogibbs.api.equilibrium import equilibrium

from gibbs import chemsetup, EquilibriumOptions, GAS, update_element_vector
from passbands import U
from trial import digest

assert digest(U/"depot/methods/reaction_path/progress.py")=="8861345d0f9aae7c39f0d684de34425307c260fbebd3dadf0ebebbdb529fd30e"
sys.path.insert(0,str(U/"depot"))
from methods.reaction_path.progress import advance

NAMES = ("H2O","CO2","CO","CH4","SO2","NH3","H2S","CS2","H2","He")
# CO + 2 H2S -> CS2 + H2O + H2, then H2S + 2 H2O -> SO2 + 3 H2.
# Last entry represents the unchanged, spectrally inactive remainder.
CHANGE = np.array([[1,0,-1,0,0,0,-2,1,1,0,0],[-2,0,0,0,1,0,-1,0,3,0,0]])


class Source:
    def __init__(self,carbon="CO",sulfur=1.):
        assert carbon in ("CO","CH4")
        assert sulfur>0.
        self.cs_boundary = None
        self.cs_profile = ""
        self.changes = CHANGE.copy()
        if carbon=="CH4":
            # CH4 + 2 H2S -> CS2 + 4 H2 with a finite methane supply.
            self.changes[0] = [0,0,0,-1,0,0,-2,1,4,0,0]
        setup = chemsetup(silent=True)
        el = setup.elements
        solar = jnp.array(setup.element_vector_reference)
        metals = [i for i,k in enumerate(el) if k not in ("H","He","e-")]
        index = [setup.species.index("He1" if k=="He" else GAS[k]) for k in NAMES]
        atom = np.array([getattr(elements,k).mass if k!="e-" else 0. for k in el])
        self.formula = np.pad(np.asarray(setup.formula_matrix)[:,index],((0,0),(0,1)))
        self.mass = atom@self.formula
        self.full_mass = jnp.array(atom@np.asarray(setup.formula_matrix))

        @jax.jit
        def quenched(logz,co,temp,pressure):
            z = 10.**logz
            b = update_element_vector(solar,metals,jnp.full(len(metals),z),
                       set_indices=[el.index("C"),el.index("S")],
                       set_values=[co*z*solar[el.index("O")],sulfur*z*solar[el.index("S")]])
            opts = EquilibriumOptions(max_iter=1200,epsilon_crit=1.e-14)
            sol,diag = equilibrium(setup,temp,pressure,b,options=opts,return_diagnostics=True)
            delta = jnp.abs(setup.formula_matrix@sol.n-b)/jnp.maximum(jnp.abs(b),1.e-8)
            return sol.x[jnp.array(index)],sol.x@self.full_mass,diag["converged"],delta.max()

        self.compute = quenched

    @lru_cache(maxsize=512)
    def state(self,z,co,temp,pressure):
        values,mu,ok,error = map(np.asarray,self.compute(*map(float,(z,co,temp,pressure))))
        if not ok or error>=1.e-6:
            raise ValueError(("ExoGibbs convergence",z,co,temp,pressure,bool(ok),float(error)))
        return np.r_[values,1.-values.sum()],float(mu)

    def profile(self,pressure,p,allow_exchange=True):
        if len(p)>23:
            x,mu = self.state(*p[23:])
        else:
            x = np.zeros(11)
            x[:7] = 10.**p[3:10]
            x[8:10] = np.array([.8547,.1453])*(1.-x.sum())
            mu = self.mass@x
        front = .01+.99/(1.+(10.**p[21]/pressure)**4)
        f = np.column_stack((np.full(len(front),10.**p[22]),10.**p[20]*front))
        cs,_,exchange = self.cs_profile.partition("+")
        if cs=="CS2-shared":
            f[:,0] *= front
        elif cs:
            from strata import pattern
            assert self.cs_boundary is None and cs.startswith("CS2-")
            f[:,0] *= pattern(pressure,cs)[7]
        if self.cs_boundary is not None:
            from retrieval import factors
            assert self.cs_boundary>0.
            f[:,0] *= 1.-factors(pressure,"CH4","power",self.cs_boundary)[3]
        changes = self.changes
        if exchange and allow_exchange:
            # After sulfur, store the depleted CO in CO2 subject to available water.
            assert cs and len(p)==23
            side,percent = exchange.split("-")
            remaining = pattern(pressure,"CO-"+side+"-4-30")[2]
            f = np.column_stack((f,(1.-remaining)*float(percent)/100.))
            changes = np.vstack((changes,[-1,1,-1,0,0,0,0,0,1,0,0]))
        r = advance(x,changes,f,self.formula)
        fractions = r.mole_fractions.T
        return fractions,(mu/r.amounts.sum(-1),fractions[8],fractions[9])

def check(carbon="CO"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    src = Source(carbon)
    records = {}
    pressure = np.geomspace(1.e-9,1.,48)
    for tag in ("uWarm","uEquilibrium3"):
        with np.load(U/tag/"thermo.npz") as f:
            ok = f["ok"]&(f["grid"][:,2,None]==1.)&(f["tp"][None,:,0]>=1000)
            rows = np.argwhere(ok)[::29]
            start = time.monotonic()
            error, conservation = [],[]
            for i,j in rows:
                z,co,_ = f["grid"][i]
                point = [np.log10(z),co,*f["tp"][j]]
                x,mu = src.state(*point)
                ix = [list(f["gas"]).index(k) for k in NAMES[:-1]]
                ref = f["vmr"][i,j,ix]
                error.append(max(abs(x[:9]-ref)))
                p = np.r_[np.full(20,-30.),-.1,-3.55,-1.,point]
                v,(m,h,he) = src.profile(pressure,p)
                conservation.append(abs(src.formula@(v*mu/m-x[:,None])).max())
                np.testing.assert_allclose(v.sum(0),1.)
            print(tag,len(rows),max(error),max(conservation),time.monotonic()-start,flush=True)
            assert max(error)<1.e-7 and max(conservation)<1.e-12
            records[tag] = dict(cases=len(rows),max_abs=max(error),conservation=max(conservation))
    dest.with_name("budget.json").write_text(json.dumps(records))
    dest.write_text(json.dumps(dict(summary="Verified single-source quench against ExoGibbs grids and checked element conservation with two variable reactions using "+carbon+". No kinetics.")))


if __name__=="__main__":
    check(*sys.argv[1:])
