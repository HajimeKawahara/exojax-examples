"""An exploratory local contrast across the largest G395H residual."""
import json
import os
from pathlib import Path

import numpy as np

from forecast import ROOT, read
from observations import inputs, total

LEFT,RIGHT = 4.572119644709994,4.643660409109933


def row(edges,mask):
    # Compare the central interval with a linear interpolation of equal flanks.
    step = RIGHT-LEFT
    bins = LEFT+step*np.arange(-1,3)
    lens = np.minimum(edges[1],bins[1:,None])-np.maximum(edges[0],bins[:-1,None])
    lens = mask*np.maximum(lens,0.)
    means = lens/lens.sum(1,keepdims=True)
    low,mid,high = means@edges.mean(0)
    a = (high-mid)/(high-low)
    contrast = means[1]-a*means[0]-(1.-a)*means[2]
    np.testing.assert_allclose(contrast@np.c_[np.ones(len(mask)),edges.mean(0)],0.,atol=1.e-10)
    return contrast


def project(edges,mask,y,c,models):
    w = row(edges,mask)
    f = {k:w@v for k,v in models.items()}
    return dict(data=w@y,error=np.sqrt(w@c@w),predicted=f,
                residual={k:w@y-value for k,value in f.items()},
                flat_excess_response=w@((edges.mean(0)>=LEFT)&(edges.mean(0)<=RIGHT)))


def prior():
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    raw,fig = read("isoNative/fits.npz"),read("singFits/fits.npz")
    sing = read("singData/public.npz")
    shifts = read("blend2/deltas.npz")
    waves = np.stack([g["lo"],g["hi"]])
    variants = {k[:-2]:v for k,v in raw.items() if k.endswith("_y")}
    cal = read("calibrated/calibration.npz")
    delta = {k:v for k,v in shifts.items() if k.startswith("uniform_")}
    delta.update({"ip_"+k:cal[k][:,0]-cal["base"][:,0] for k in cal["variants"]})
    report = {}
    for name,mask in (("native",g["use"]),("guard",g["use"]&~g["guard"])):
        result = project(waves,mask,y,total(g,"correlated"),variants)
        v = row(waves,mask)
        result["shifts"] = {k:v@d for k,d in delta.items()}
        report[name] = result
    for name in ("sing","singStrict"):
        w,h = sing["wave"],sing["width"]/2.
        mask = sing["strict"] if name=="singStrict" else np.ones(len(w),bool)
        r,s = sing["radius"],sing["sigma"]
        pred = {k[len(name)+1:-2]:v for k,v in fig.items() if k.startswith(name+"_") and k.endswith("_y")}
        report[name] = project(np.stack([w-h,w+h]),mask,1.e6*r**2,np.diag((2.e6*r*s)**2),pred)
    for key,x in report.items():
        print(key,x["data"],x["error"],x["residual"]["uniform"])
    out.with_name("contrast.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Residual chosen after the G395H search. Record the same sideband diagnostic in F444W without a new decision.",
                   metrics={k:dict(value=x["residual"]["uniform"],unit="ppm") for k,x in report.items()})))


if __name__=="__main__":
    prior()
