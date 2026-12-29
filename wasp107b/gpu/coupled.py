"""Profile the sulfur budget after MIRI release, without repeating the test."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from chemistry import BULK,chemical_state,engine,redistribute
from forecast import ROOT,read
from joint import Joint,compile_grid,released
from model import LOW,HIGH,SCALE,START
from observations import inputs

# Coordinates after BULK are enrichment, C/O, deep and upper oxidation, log step pressure.
LOWER = np.r_[LOW[BULK],-1.,.10,-8.,-8.,-8.]
UPPER = np.r_[HIGH[BULK],2.5,.98,-.001,-.001,-2.]
UNIT = np.r_[SCALE[BULK],.5,.2,1.,1.,1.]


def run(grid,experiments):
    out = Path(os.environ["MCEG_RESULT"])
    g,y,data = inputs(),np.load(ROOT/"score/released.npy"),released()
    s = read("reportedAxes/weights.npz")
    h = s["MIRI_weights"]
    cut = slice(-len(h),None)
    np.testing.assert_array_equal(s["MIRI_edges"],data["MIRI"][0])
    assert list(data)[-1]=="MIRI"
    sd = float(np.atleast_1d(s["MIRI_max_error"])[0])
    assert abs(sd-54.462)<.001
    obs = {k:Joint(g,y,data,k) for k in ("means","columns")}
    init = {k:read("chem"+a+"/chemistry.npz")["sulfurColor_p"] for k,a in (("means","Means"),("columns","Native"))}
    temps = list(map(int,grid.split(",")))
    tables,pred,pressure = compile_grid(temps,g,data)
    fc = engine()
    solar = np.array(fc.getElementAbundances())
    @lru_cache(64)
    def equilibrium(z,co,t):
        a,ok,_ = chemical_state(fc,solar,z,co,np.full(len(pressure),float(t)),np.log10(pressure))
        assert ok.all()
        return a
    results,values,warm = {},{},{}
    for t in temps:
        xs = tuple(map(jnp.asarray,tables.pop(t)))
        for mode in experiments.split(","):
            case,test = mode.split("_")
            d = obs[case]
            def calculate(p):
                z,co,deep,upper,pc = p[6:]
                frac = deep
                if test=="vary":
                    f = 1./(1.+(pressure/10.**pc)**2)
                    frac = np.log10((1.-f)*10.**deep+f*10.**upper)
                n = redistribute(equilibrium(z,co,t),frac)
                q = START.copy()
                q[BULK],q[3:10] = p[:len(BULK)],0.
                return np.asarray(pred(q,n[:7],xs,(n[-1],n[7],n[8])))
            def residual(p):
                model = calculate(p)
                z = d.obs["G395H"].residual(model[:len(y)])
                if test=="contrast":
                    z = np.r_[z,h@(data["MIRI"][1]-model[cut])/sd]
                elif test in ("joint","vary"):
                    z = d.residual(model)
                else:
                    assert test=="train"
                return np.r_[z,(p[3:5]-START[10:12])/SCALE[10:12]]
            free = np.array([0,*range(2,11 if test=="vary" else 9)])
            label = mode+"_"+str(t)
            start = np.r_[init[case][:-1],-3.,-5.]
            seeds = [start]
            near = warm.get(mode,warm.get(case+"_joint",warm.get(case+"_train",start))).copy()
            if test=="vary":
                near[9:] = [-4.,-4.5]
                start[9:] = [-.1,-4.]
            else:
                start[8] = -1.9
                if np.array_equal(start,near):
                    near[8] = -.35
            seeds.append(near)
            fits = []
            for p in seeds:
                def state(u):
                    q = p.copy()
                    q[1] = t
                    q[free] = u*UNIT[free]
                    return q
                sol = least_squares(lambda x:residual(state(x)),p[free]/UNIT[free],
                           bounds=(LOWER[free]/UNIT[free],UPPER[free]/UNIT[free]),
                           ftol=1.e-7,xtol=1.e-6,max_nfev=65,diff_step=1.e-5)
                fits.append((2*sol.cost,state(sol.x),int(sol.status)))
            cost,p,status = min(fits,key=lambda r:r[0])
            warm[mode] = p
            model = calculate(p)
            values[label+"_y"],values[label+"_p"] = model,p
            rec = dict(cost=cost,p=p.tolist(),status=status,spread=abs(fits[1][0]-fits[0][0]),
                       contrast=h@model[cut],visits=d.costs(model),prior=float(np.sum(((p[3:5]-START[10:12])/SCALE[10:12])**2)))
            results[label] = rec
            print(label,round(cost,2),status,round(rec["contrast"],1),np.round(p,4),flush=True)
            np.savez(out.with_name("fits.npz"),**values)
            out.with_name("profiles.json").write_text(json.dumps(results,indent=2))
    out.write_text(json.dumps(dict(summary="Trade-off in the sulfur budget across the spent observations. Isothermal profile grid with two initializations and exploratory oxidation profiles.",
                    metrics={k:dict(value=v["cost"],unit="chi2") for k,v in results.items()})))


if __name__=="__main__":
    run(*sys.argv[1:])
