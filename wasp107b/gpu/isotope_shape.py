"""Conditional resolution, line shifts and concentration of CO isotope residuals."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

from forecast import ROOT,read,smooth_control
from observations import inputs
from subbin import GAS,calculate


def run(source=None):
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    f = read("isoMeans/fits.npz")
    cal = read("calibrated/calibration.npz")
    water = read("waterLines/changes.npz")
    optics = np.column_stack([cal[a][:,0]-cal[b][:,0] for a,b in
            (("plus","minus"),("red","blue"),("wide","narrow"),("cool","hot"))])
    full = f["uniform_y"]
    templates = {"minorCO":full-f["ratio0.0-1.0_y"]}
    if source:
        other = read(source+"/fits.npz")
        templates = {k:full-other["means_no"+k+"_y"] for k in ("13CO","C18O")}
    names = tuple(templates)
    t = np.column_stack(list(templates.values()))
    smooth = t-smooth_control(g,t)
    np.testing.assert_allclose(g["b"]@smooth,0.,atol=1.e-7)
    rivals = np.column_stack([full-f["no"+k+"_y"] for k in GAS]+[full-f["ratio1.0-0.0_y"]])
    clean = rivals-smooth_control(g,rivals)
    extra = np.column_stack([water["isoMeans_uniform_"+k] for k in ("minor","HDO","HITRAN")])
    results,metrics,weights = {},{},{}
    count = 0
    for label,x,ctrl,law in [
            ("shape",smooth,np.column_stack([optics,clean]),"correlated"),
            ("water",smooth,np.column_stack([optics,clean,extra]),"correlated"),
            ("formal",smooth,np.column_stack([optics,clean]),"formal"),
            ("broad",smooth,np.column_stack([optics,clean]),"broad"),
            ("refit",t,np.column_stack([optics,rivals]),"correlated")]:
        ctrl /= np.linalg.norm(ctrl,axis=0)
        rows,cov,w,labels = calculate(g,f,y,x,ctrl,label,law,names)
        for k,group in rows.items():
            count += len(group)
            row = group["center"]
            i = labels.index((k,"center",names.index(k)))
            weights[label+"_"+k] = w[:,i]
            # The control and the observed spectrum agree on every measured mean
            # for the shape test. Bin-by-bin contributions are additive.
            terms = w[:,i]*(y-full+x[:,names.index(k)])
            np.testing.assert_allclose(terms.sum(),row["z"])
            blocks = np.floor((g["wave"]-2.87)/.04).astype(int)
            row["regions"] = {f"{2.87+.04*j:.2f}":terms[blocks==j].sum() for j in np.unique(blocks)}
            row["tail_conservative"] = 2.*ndtr(-abs(row["z"])/max(1.,max(row["time_factor"])))
            metrics[label+"_"+k] = dict(value=row["z"],unit="standard deviations")
            print(label,k,row["z"],row["expected"],max(row["time_factor"]),flush=True)
        results[label] = rows
    np.savez(dest.with_name("weights.npz"),**weights)
    dest.with_name("shape.json").write_text(json.dumps(dict(count=count,tests=results),indent=2))
    dest.write_text(json.dumps(dict(summary="Exploratory isotope directions after removing refitted gas patterns and calibration. Compare velocity controls, masks and water sensitivity.",metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
