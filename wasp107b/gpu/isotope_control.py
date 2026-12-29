"""Check the fixed CO isotope response against other gas, stellar and instrument shapes."""
import json
import os
from pathlib import Path

import numpy as np

from forecast import ROOT,read,smooth_control
from increment import decomposition
from linecheck import check
from observations import inputs,matched,means,Observation,total
from subbin import GAS


def run():
    out = Path(os.environ["MCEG_RESULT"])
    y = np.load(ROOT/"score/released.npy")
    g = inputs()
    c = total(g,"correlated")
    f = read("isoMeans/fits.npz")
    cal = read("calibrated/calibration.npz")
    water = read("waterLines/changes.npz")
    fits = read("bandPatterns/fits.npz")
    labels = ["main","earth"]+["frac"+str(k) for k in (.1,.5,2.,4.,8.)]
    curves = {k:fits["means_"+k+"_y"] for k in labels}
    lo,hi = means(g,c),Observation(y,c,g["wave"],mask=g["use"])
    report = decomposition(hi,lo,curves,[("earth",k) for k in labels if k!="earth"])
    # Use a common uncertainty for both signal shapes, estimated on the means.
    p = f["uniform_native_jac"]
    design = np.vstack([lo.white(lo.observe(p)),f["uniform_jac"][-3:]])
    _,s,vt = np.linalg.svd(design,full_matrices=False)
    prior = p@(vt.T/s)
    optics = np.column_stack([cal[a][:,0]-cal[b][:,0] for a,b in
                               (("plus","minus"),("red","blue"),("wide","narrow"),("cool","hot"))])
    model = f["uniform_y"]
    def shape(x):
        return x-smooth_control(g,x)
    refit = shape((model-f["ratio0.0-1.0_y"])[:,None])
    pure = shape(-f["ratio0.0-1.0_change"][:,None])
    layout = read("isoLayers/jacobian.npz")
    other = np.column_stack([layout["omit_"+k] for k in GAS]+[-f["ratio1.0-0.0_change"]])
    # Remove the minor contribution from total CO to vary the main CO alone.
    other[:,2] += f["ratio0.0-1.0_change"]
    rivals = np.column_stack([optics,shape(other)])
    stress = read("stress/fits.npz")
    additional = np.column_stack([*(stress[k+"_y"]-stress["base_y"] for k in ("spot","gradient","partial")),
                 *(water["isoMeans_uniform_"+k] for k in ("minor","HDO","HITRAN")),
                 cal["smooth"][:,0]-cal["base"][:,0],cal["quarter"][:,0]-cal["base"][:,0]])
    w = g["wave"]
    keep = g["use"]
    masks = dict(full=keep,strict=matched(g,.99)[1],guard=~g["guard"],blue=w<4.72,red=w>=4.72,
                 noPeak=(w<4.864)|(w>4.916),noCore=(w<4.714)|(w>4.896),
                 noWing=(w<4.572)|(w>4.644),noRed=(w<4.714)|(w>4.966))
    rows,metrics = {},{}
    for key,mask in masks.items():
        ctrl = rivals.copy()
        ctrl /= np.linalg.norm(ctrl,axis=0)
        opts = [("fixed",pure,ctrl,prior),("refit",refit,ctrl,prior)]
        if key=="full":
            extra = np.column_stack([ctrl,additional/np.linalg.norm(additional,axis=0)])
            opts += [("extended",pure,extra,prior),("doubled",pure,ctrl,2.*prior),
                     ("unrestricted",pure,np.column_stack([ctrl,prior/np.linalg.norm(prior,axis=0)]),prior*0.)]
        for label,t,modes,u in opts:
            a = key+"_"+label
            row = check(g,c,y,model,modes,u,t,keep&mask,names=("minor",))["gas"]["minor"]
            rows[a] = row
            metrics[a] = dict(value=row["z"],unit="standard deviations")
    report["checks"] = rows
    out.with_name("controls.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Refitted and fixed rare CO isotope controls. Every withheld region remains conditioned on all 528 means.",metrics=metrics)))


if __name__=="__main__":
    run()
