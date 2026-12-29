"""Explore gas lines with every observed training mean preserved exactly."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from forecast import read, ROOT, smooth_control
from observations import inputs, means, matched, total, Conditional
from subbin import GAS, shift


def check(g, c, y, model, free, prior, signal, mask, scan=False,names=GAS[:5]):
    cond = Conditional(g,c,mask)
    r = cond.white(y[mask]-cond.mean(model))
    def x(t):
        return cond.white(cond.project(t))
    S = x(signal)
    U = x(prior)
    def solve(t):
        return t-U@np.linalg.solve(np.eye(U.shape[1])+U.T@U,U.T@t)
    modes = x(free)
    result = {}
    for i,name in enumerate(names):
        rivals = np.column_stack([modes,np.delete(S,i,axis=1)])
        q = solve(rivals)
        a = S[:,i,None]
        if scan:
            a = x(np.column_stack([shift(g,signal[:,i],k) for k in range(-25,26)]))
        z = solve(a)
        z -= q@np.linalg.lstsq(rivals.T@q,rivals.T@z,rcond=1.e-11)[0]
        z /= np.sqrt(np.sum(z*a,axis=0))
        null = z.T@(r+S[:,i])
        expected = z.T@S[:,i]
        np.testing.assert_allclose((z*z).sum(0)+((U.T@z)**2).sum(0),1.,atol=1.e-5)
        mid = len(null)//2
        row = dict(z=null[mid],expected=expected[mid],residual=null[mid]-expected[mid],
                   amplitude=null[mid]/expected[mid],sd=1./expected[mid])
        if scan:
            row.update(scan=null.tolist(),forecast=expected.tolist())
        result[name] = row
    print(len(r),[(k,round(v["z"],2),round(v["expected"],2)) for k,v in result.items()],flush=True)
    return dict(rank=len(r),gas=result)


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    f = read("isoMeans/fits.npz")
    y = np.load(ROOT/"score/released.npy")
    np.testing.assert_allclose(g["b"]@y,g["u"],atol=1.e-6)
    cal = read("calibrated/calibration.npz")
    lay = read("isoLayers/jacobian.npz")
    stress = read("stress/fits.npz")
    dif = np.column_stack([lay["omit_"+k] for k in GAS])
    signal = dif-smooth_control(g,dif)
    refit = np.column_stack([f["uniform_y"]-f["no"+k+"_y"] for k in GAS])
    reshape = refit-smooth_control(g,refit)
    assert np.max(abs(g["b"]@signal))<1.e-7
    jac = f["uniform_native_jac"]
    free = np.column_stack([cal[a][:,0]-cal[b][:,0] for a,b in
                             (("plus","minus"),("red","blue"),("wide","narrow"),("cool","hot"))])
    other = np.column_stack([stress[k+"_y"]-stress["base_y"] for k in ("spot","gradient","partial")])
    colors = np.column_stack([f[k+"_y"]-f["uniform_y"] for k in ("color","ratio2.0-1.0","ratio1.0-2.0")])
    all_modes = np.column_stack([free,other,colors])
    results,metrics = {},{}
    masks = {"matched":g["use"],"strict":matched(g,.99)[1],"outside_guard":~g["guard"],
             "NRS1":~g["d"],"NRS2":g["d"],"blue":g["wave"]<3.17,
             "mid":(g["wave"]>=3.17)&(g["wave"]<4.5),"red":g["wave"]>=4.5}
    labels = (*masks,"formal","broad","doubled","no_constraint","extra_modes","reshaped")
    water = "--water" in sys.argv
    if water:
        changes = read("waterLines/changes.npz")
        labels = ("minor","HDO","HITRAN","water_modes")
    if "--drop" in sys.argv:
        # Keep all means fixed and withhold just these native contrasts.
        w = g["wave"]
        masks = {f"{lo:.2f}":(w<lo-.006)|(w>lo+.046)
                 for lo in np.arange(2.87,w.max(),.04) if np.any((w>=lo)&(w<lo+.04))}
        masks.update(CO=(w<4.50)|(w>5.),CH4=(w<3.28)|(w>3.36),
                     excess=(w<4.57212)|(w>4.64366),outside_red=w<4.5)
        labels = list(masks)
    for label in labels:
        c = total(g,label if label in ("formal","broad") else "correlated")
        b = means(g,c)
        design = np.vstack([b.white(b.observe(jac)),f["uniform_jac"][-3:]])
        _,s,vt = np.linalg.svd(design,full_matrices=False)
        prior = jac@(vt.T/s)
        nuisance = free
        model = f["uniform_y"]
        if water:
            alt = dif.copy()
            if label=="water_modes":
                nuisance = np.column_stack([free,*[changes["isoMeans_uniform_"+k] for k in labels[:-1]]])
            else:
                dy = changes["isoMeans_uniform_"+label]
                model = model+dy
                alt[:,GAS.index("H2O")] += dy
            signal = alt-smooth_control(g,alt)
            assert np.max(abs(g["b"]@signal))<1.e-7
        if label=="extra_modes":
            nuisance = all_modes
        if label=="doubled":
            prior *= 2.
        if label=="no_constraint":
            nuisance = np.column_stack([free,prior])
            prior = np.zeros_like(prior)
        mask = g["use"]&masks.get(label,g["use"])
        print(label,end=" ",flush=True)
        results[label] = check(g,c,y,model,nuisance,prior,
                                reshape if label=="reshaped" else signal,mask,label=="matched")
        metrics[label] = dict(value=results[label]["gas"]["H2O"]["z"],unit="standard deviations")
        if "--drop" in sys.argv:
            dest.with_name("lines.json").write_text(json.dumps(results,indent=2))
    dest.with_name("lines.json").write_text(json.dumps(results,indent=2))
    dest.write_text(json.dumps(dict(summary="Exploratory line-shape checks with all means conserved. Subsets conditioned on all measured means.",
                                   metrics=metrics)))


if __name__=="__main__":
    run()
