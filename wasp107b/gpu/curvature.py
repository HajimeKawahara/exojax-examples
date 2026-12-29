"""Sensitivity of the existing time weights to transit curvature using synthetic flux only."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from noise import flux


def row(w,design):
    weighted = w[:,:,None]*design.T
    return (np.linalg.inv(design@weighted)[:,0]@design)*w


def run():
    out = Path(os.environ["MCEG_RESULT"])
    geom = np.load("work/split/train.npz")
    data = np.load("work/noise2/scores.npz")
    block = geom["block"]+5*geom["d"]
    results = []
    for j,design in enumerate(data["fit"]):
        use = block==j
        t = data["time"][int(j>=5)]
        def model(r,q):
            return flux(t,r,data["t0"],*q)
        # Recover the fixed design parameters from its noise-free fiducial curve.
        def resid(q):
            return (model(.144,q)-design[1])*1.e6
        fit = least_squares(resid,[.2,.4],bounds=(0.,1.),ftol=1.e-12,xtol=1.e-12)
        err = np.max(abs(resid(fit.x)))
        print(j,"design ppm",err,flush=True)
        assert err<.01
        w = data["error"][use].astype(float)**-2
        original = row(w,design)
        standard = np.sqrt(np.sum(np.divide(original**2,w,out=np.zeros_like(w),where=w>0),axis=1))
        for depth in (19000.,20000.,21000.,22000.,23000.):
            r = np.sqrt(depth*1.e-6)
            def F(radius):
                return model(radius,fit.x)
            light = F(r)
            derivative = (F(r+1.e-5)-F(r-1.e-5))/(4.e-5*r)
            z = np.stack([derivative,light,light*(t-t.mean())*24])
            delta = row(w,z)-original
            change = np.sqrt(np.sum(np.divide(delta**2,w,out=np.zeros_like(w),where=w>0),axis=1))
            recovered = original@(light-design[1])*1.e6
            results.append(dict(block=j,depth=depth,design_error_ppm=float(err),
                weight_norm_change=max(change/standard),differential=max(abs(original@derivative-1.)),
                bias_ppm=max(abs(recovered-(depth-.144**2*1.e6)))))
    maxima = {k:max(v[k] for v in results) for k in ("design_error_ppm","weight_norm_change","differential","bias_ppm")}
    print(maxima)
    out.with_name("curvature.json").write_text(json.dumps(dict(maxima=maxima,cases=results),indent=2))
    out.write_text(json.dumps(dict(summary="Synthetic radius sensitivity of fixed time weights measured. Screen for consequential calibration dependence.",
        metrics={k:dict(value=v,unit="ppm" if k.endswith("_ppm") else "fraction") for k,v in maxima.items()})))


if __name__=="__main__":
    run()
