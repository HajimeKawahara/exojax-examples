"""Isolate the methane prediction when transporting the Sing et al. abundances."""
import json
from math import comb
import os
from pathlib import Path

import jax
import numpy as np

from detector import response, sample
from forecast import ROOT, read
from isotopes import load_iso
from model import GASES
from observations import inputs, means, Observation, total
from predictive import directions
from refits import extraction, PUBLISHED
from retrieval import BASE, Fit, fit, forward


def substitute(a, b, contrast):
    groups = dict(scale=[0,2,10,11], T=[1], **{k:[i+3] for i,k in enumerate(GASES)})
    n = len(groups)
    grid = []
    for bits in range(2**n):
        p = a.copy()
        for j, ix in enumerate(groups.values()):
            if bits & (1<<j):
                p[ix] = b[ix]
        grid.append(contrast(p))
    changes = {}
    for j,k in enumerate(groups):
        # Average over orders by the set of parameters already switched.
        steps = {i:grid[i+(1<<j)]-x for i,x in enumerate(grid) if not i & (1<<j)}
        changes[k] = sum(x/comb(n-1,i.bit_count()) for i,x in steps.items())/n
    np.testing.assert_allclose(sum(changes.values()),grid[-1]-grid[0])
    return changes


def run():
    out = Path(os.environ["MCEG_RESULT"])
    g, pub = inputs(), read("singData/public.npz")
    c = total(g,"correlated")
    obs = dict(means=means(g,c),
               native=Observation(np.load(ROOT/"score/released.npy"),c,g["wave"],mask=g["use"]),
               public=extraction(pub,"sing"))
    v, names, ref = directions(g,c)
    i = list(names).index("means_noCH4")
    f = read("isoMeans/fits.npz")
    art, _, high, predict = load_iso()
    a,w = response(np.asarray(art.nu_grid),g,public=(pub["wave"],pub["width"]),order=16)
    raw = jax.jit(predict)
    public = jax.jit(lambda p,x:sample(a,w,high(p,x)))
    free = tuple(j for j in BASE if j!=6)
    states, rows, spectra = {},{},{}
    for case,job in zip(obs,("pairedMeans","pairedNative","singFits")):
        data = read(job+"/fits.npz")
        prefix = "sing_" if case=="public" else "reference_"
        models = {tag:Fit.read(data,prefix+tag) for tag in ("uniform","noCH4",*PUBLISHED)}
        engine = public if case=="public" else raw
        for tag,sol in models.items():
            factors = f["noCH4_f" if tag=="noCH4" else "uniform_f"]
            np.testing.assert_allclose(engine(sol.p,factors),sol.y,atol=1.e-5,rtol=0.)
        states[case+"_without_CH4"] = models["noCH4"].p
        for tag, published in PUBLISHED.items():
            key = case+"_"+tag
            q = states[key] = states[key+"_without_CH4"] = models[tag].p
            np.testing.assert_allclose(np.r_[q[1],q[3:10]],published)
            starts = []
            for p in (q.copy(),models["uniform"].p.copy()):
                p[6] = q[6]
                sol = fit(obs[case],forward(engine,f["uniform_f"]),p,free,name=key,maxiter=140)
                starts.append(sol)
            best = min((s for s in starts if s.status>0),key=lambda s:s.cost)
            states[key+"_methane"] = best.p
            rows[key] = dict(free=models["uniform"].cost, transported=models[tag].cost,
                             fixed=best.cost, omitted=models["noCH4"].cost,
                             spread=abs(starts[0].cost-starts[1].cost), status=[int(s.status) for s in starts])
    for key,p in states.items():
        spectra[key] = np.asarray(raw(p,f["noCH4_f" if key.endswith("_without_CH4") else "uniform_f"]))
    def contrast(p):
        return v[i]@np.asarray(raw(p,f["uniform_f"]))-ref[i]
    shifts = substitute(states["means_ATMO"],states["means_NEMESIS"],contrast)
    z = {k:v[i]@x-ref[i] for k,x in spectra.items()}
    np.testing.assert_allclose(sum(shifts.values()),z["means_NEMESIS"]-z["means_ATMO"])
    np.savez(out.with_name("states.npz"),**states)
    np.savez(out.with_name("spectra.npz"),**spectra)
    out.with_name("abundances.json").write_text(json.dumps(dict(costs=rows,shifts=shifts,z=z),indent=2))
    out.write_text(json.dumps(dict(summary="Separate methane abundance from the remaining transported parameters and predict the same contrast.",
        metrics={k:dict(value=t,unit="contrast standard deviations") for k,t in shifts.items()})))


if __name__=="__main__":
    run()
