"""Challenge the seven free gases with equilibrium and illustrative quench states."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

from equilibrium import chemical_state, engine
from grid import ROOT
from model import load, START, LOW, HIGH, SCALE
from observations import inputs, total, means, Observation

# log enrichment, C/O, log fraction of H2S oxidized, quench temperature.
CHEM = ["log_OH", "C/O", "log_oxidation", "T_quench"]
BULK = [0,1,2,10,11,14]


def redistribute(state, log_fraction):
    # Conserve atoms and mass using H2S + 2 H2O -> SO2 + 3 H2 as bookkeeping.
    # This relaxation is a sulfur budget, with no kinetic interpretation.
    n = 10.**state.T
    change = 10.**log_fraction * np.minimum(n[6],.5*n[0])
    n[6] -= change
    n[0] -= 2.*change
    n[4] += change
    n[7] += 3.*change
    n /= (1.+change)
    return n


def run(training, released=None, mode="standard"):
    if released=="means":
        released = None
    dest = Path(os.environ["MCEG_RESULT"])
    table = dict(np.load(ROOT/"thermo/equilibrium.npz"))
    assert table["ok"].all()
    interp = RegularGridInterpolator(tuple(table[k] for k in ("z","co","t","lp")),table["log"])
    g = inputs()
    iso = training.startswith("iso")
    c = total(g,"correlated" if iso else "base")
    obs = means(g,c) if released is None else Observation(np.load(ROOT/released/"released.npy"),
                                  c,g["wave"],mask=g["use"] if iso and training!="isoAll" else None)
    best = np.load(ROOT/training/"fits.npz")["uniform_p"]
    if iso:
        from isotopes import load_iso
        art,_,_,pred = load_iso()
    else:
        art,_,_,pred = load()
    predict = jax.jit(pred)
    lp = np.log10(art.pressure)
    fc = engine()
    solar = np.array(fc.getElementAbundances())

    @lru_cache(maxsize=100)
    def direct(z,co,t,level):
        l = lp if level is None else np.array([float(level)])
        value,valid,_ = chemical_state(fc,solar,z,co,np.full(len(l),t),l)
        assert valid.all()
        return np.broadcast_to(value,(len(lp),len(value[0])))

    outputs, scores = {}, {}
    low = np.r_[LOW[BULK],-1.,.1,-10.,1000.]
    high = np.r_[HIGH[BULK],2.5,.98,-.001,2000.]
    scale = np.r_[SCALE[BULK],.5,.2,1.,250.]

    def optimize(key,level=None,strict=False,color=False):
        free = np.array([0,1,2,3,4,6,7]+([8] if not strict else [])+
                        ([9] if level is not None else [])+([5] if color else []))
        def evaluate(q,exact):
            z,co,lf,tq = q[-4:]
            t = q[1] if level is None else tq
            if exact:
                values = direct(z,co,t,level)
            else:
                l = lp if level is None else np.full_like(lp,level)
                values = interp(np.column_stack([np.tile([z,co,t],(len(lp),1)),l]))
            n = redistribute(values, -np.inf if strict else lf)
            p = START.copy()
            p[BULK] = q[:len(BULK)]
            p[3:10] = 0.
            y = predict(p,n[:7],bulk=(n[-1],n[7],n[8]))
            return np.asarray(y),n

        def refine(start,exact):
            def state(x):
                q = start.copy()
                q[free] = x*scale[free]
                return np.clip(q,low,high)

            def fun(x):
                q = state(x)
                y,_ = evaluate(q,exact)
                return np.r_[obs.residual(y),(q[3:5]-START[10:12])/SCALE[10:12]]

            fit = least_squares(fun,start[free]/scale[free],bounds=(low[free]/scale[free],high[free]/scale[free]),
                                ftol=2.e-7,xtol=1.e-6,max_nfev=70,diff_step=1.e-5)
            p = state(fit.x)
            if exact:
                outputs[key+"_jac"] = fit.jac/scale[free]
                outputs[key+"_free"] = free
            print(key,"direct" if exact else "table",round(2.*fit.cost,4),fit.nfev,fit.status,np.round(p,5),flush=True)
            return 2.*fit.cost,p,fit.status

        seeds = [(1.5,.45,890.),(.9,.21,680.),(1.85,.68,980.)]
        if level is not None:
            seeds = [(1.5,.45,best[1]),(.9,.25,best[1])]
        results = []
        for z,co,t in seeds:
            q = np.r_[best[BULK],z,co,-1.6,1400.]
            q[1] = t
            results.append(refine(q,False))
        _,initial,_ = min(results,key=lambda r:r[0])
        value,p,status = refine(initial,True)
        y,n = evaluate(p,True)
        error = np.linalg.norm(obs.white(obs.observe(y-evaluate(p,False)[0])))
        scores[key] = dict(value=float(value),unit="chi2")
        outputs.update({key+"_p":p,key+"_y":y,key+"_vmr":n,key+"_interp":error,key+"_status":status})
        np.savez(dest.with_name("chemistry.npz"),**outputs)

    if mode=="color":
        optimize("equilibriumColor",strict=True,color=True)
        for level in (-1.,0.,1.,2.):
            optimize("quenchColor"+str(int(level)),level=level,color=True)
    else:
        optimize("equilibrium",strict=True)
        optimize("sulfur")
        optimize("sulfurColor",color=True)
        for level in (-1.,0.,1.,2.):
            optimize("quench"+str(int(level)),level=level)
    dest.write_text(json.dumps(dict(
        summary="FastChem nulls and quench states refitted directly. Check sulfur relaxation and model dependence.",
        metrics=scores)))


if __name__=="__main__":
    run(*sys.argv[1:])
