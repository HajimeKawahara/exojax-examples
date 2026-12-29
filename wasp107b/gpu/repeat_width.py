"""Repeat the guarded observing design with identical photons at different sampling."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular

from forecast import read, ROOT, NOISE
from noise import chunks
from observations import inputs, matched, means, Observation, total
from observing import PRIMARY, margin, measured_design
from width import experiment


def designs(g,c):
    bins,cols = matched(g,.99)
    yield "all",Observation(np.zeros(len(c)),c,g["wave"])
    yield "means",means(g,c)
    yield "strictMeans",means(g,c,bins)
    yield "strictNative",Observation(np.zeros(len(c)),c,g["wave"],mask=cols)
    for width in (1,2,3):
        for phase in range(width):
            yield f"width{width}_{phase}",experiment(g,c,width,phase)


def run(water=False):
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    noise = {k:total(g,k) for k in NOISE}
    c = noise["correlated"]
    time = np.load("work/noise2/scores.npz")["score"]
    cal = read("calibrated/calibration.npz")
    a,b = read("fineIso/depths.npz"),read("superfineIso/depths.npz")
    budget = json.loads((ROOT/"superfineIso/check.json").read_text())["line_budget"]
    check = json.loads((ROOT/"repeat/requirements.json").read_text())
    rng = np.random.default_rng(1077958 if water else 1077929)
    if water:
        old = read("isoMeans/fits.npz")
        new = read("waterIsotopes/fits.npz")
        prev = read("samplingCosts/weights.npz")
        costs = json.loads((ROOT/"samplingCosts/costs.json").read_text())
    events,weights,metrics = {},{},{}
    for tag,obs in designs(g,c):
        if water and tag not in ("all","means","width1_0"):
            continue
        for gas,(left,right) in PRIMARY.items():
            key = tag+"_"+gas
            modes = np.column_stack([np.ones(len(c)),g["d"]])
            if water:
                # Remove both measured shifts, including their refitted nuisance terms.
                shifts = np.column_stack([new["isoMeans_"+k+"_y"]-old[k+"_y"] for k in (left,right)])
                modes = np.column_stack([modes,shifts])
            z = obs.white(obs.observe(modes))
            def shapes(k):
                j = list(cal["names"]).index(k)
                r = np.stack([cal[v][:,j] for v in cal["variants"]],axis=1)
                spectra = np.column_stack([r,r+(b[k]-a[k])[:,None]])
                x = obs.white(obs.observe(spectra-a[right][:,None]))
                return x-z@np.linalg.lstsq(z,x,rcond=None)[0]
            u,gap = margin(shapes(left),shapes(right))
            w = solve_triangular(obs.L.T,u,lower=False)
            if obs.project is None:
                v = np.zeros(len(c))
                v[obs.mask] = w
            else:
                v = obs.project.T@w
            np.testing.assert_allclose([v.sum(),v@g["d"]],0.,atol=1.e-9)
            sigmas = {k:np.sqrt(v@cov@v) for k,cov in noise.items()}
            extra = v@(c-g["cov"])@v+np.linalg.norm(v@g["shared"])**2
            scores = v[None]@time
            sigmas["time"] = max(np.sqrt(np.sum(chunks(scores,t)**2)+extra) for t in (1,10,20,40,80))
            d = (gap-2.*budget*sigmas["base"])/max(sigmas.values())
            if tag=="all" and not water:
                np.testing.assert_allclose(d,check[gas]["free_levels"]["protected"],rtol=1.e-5)
            test = measured_design(d,rng)
            weights[key] = v
            events[key] = dict(n=len(obs.data),d=d,gap=gap,noise=sigmas,test=test)
            if water:
                np.testing.assert_allclose(v@shifts,0.,atol=1.e-8)
                l,r = prev[key]@shifts
                ref = costs[key]
                weakened = ref["d"]+(min(l,0.)-max(r,0.))/max(ref["noise"].values())
                events[key].update(original_d=ref["d"],left=l,right=r,reused_d=weakened,
                                   reused_test=measured_design(weakened,rng))
            metrics[key] = dict(value=test["design"],unit="independent transits")
            print(tag,gas,len(w),round(d,5),test["design"],flush=True)
    np.savez(out.with_name("weights.npz"),**weights)
    out.with_name("costs.json").write_text(json.dumps(events,indent=2))
    out.write_text(json.dumps(dict(summary="Separate robust observing requirements for matched samplings. Each fixed pair gets its own signed contrast.",metrics=metrics)))


if __name__=="__main__":
    run(sys.argv[1:]==["water"])
