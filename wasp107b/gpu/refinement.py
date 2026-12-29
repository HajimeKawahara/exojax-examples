"""Compare numerical changes in the fitted and extra information subspaces."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from forecast import ROOT,read
from model import LOW,HIGH,SCALE,START
from observations import inputs,Observation,means,total
from refits import extraction
from retrieval import Fit


def run():
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    c = total(g,"correlated")
    b = means(g,c)
    dst = Path(os.environ["MCEG_RESULT"])
    cases = {"isoMeans":b,"isoNative":Observation(y,c,g["wave"],mask=g["use"]),
             "isoAll":Observation(y,c,g["wave"]),"singFits":extraction(read("singData/public.npz"),"sing")}
    records,metrics = {},{}
    for (tag,obs),job in zip(cases.items(),("superfineIso","directNative","directAll","directSing")):
        f = read(tag+"/fits.npz")
        prefix = "sing_" if tag=="singFits" else ""
        if job=="superfineIso":
            spectra = read(job+"/depths.npz")
            spectra.update({"lower_"+k:y for k,y in read("fineIso/depths.npz").items()})
        else:
            spectra = read(job+"/direct.npz")
        rows = records[tag] = {}
        def white(y):
            return obs.white(obs.observe(y))
        base = spectra["uniform"]-f[prefix+"uniform_y"]
        for k,s in spectra.items():
            if k.startswith("lower_") or prefix+k+"_chi" not in f:
                continue
            fit = Fit.read(f,prefix+k)
            p,i = fit.p,fit.free
            err = s-fit.y
            r = np.r_[obs.residual(s),(p[10:12]-START[10:12])/SCALE[10:12],0.]
            high = HIGH.copy()
            if k=="COcap":
                high[5] = np.log10(.02)
            opt = lsq_linear(fit.jac*SCALE[i],-r,bounds=((LOW[i]-p[i])/SCALE[i],(high[i]-p[i])/SCALE[i]))
            assert opt.success
            d = np.linalg.norm(white(err))
            row = rows[k] = dict(raw=d,relative=np.linalg.norm(white(err-base)),
                     grid=np.linalg.norm(white(s-spectra["lower_"+k])),
                     retrieval=fit.cost,direct=r@r,linear=2.*opt.cost,
                     shift=(opt.x*SCALE[i]).tolist())
            if tag=="isoNative":
                row["binned"] = np.linalg.norm(b.white(b.observe(err)))
                row["extra"] = np.sqrt(max(0.,d*d-row["binned"]**2))
            print(tag,k,[round(row[x],4) for x in ("raw","relative","grid","retrieval","direct","linear")],flush=True)
        metrics[tag] = dict(value=max(r["grid"] for r in rows.values()),unit="noise norm")
    dst.with_name("changes.json").write_text(json.dumps(records,indent=2))
    dst.write_text(json.dumps(dict(summary="Evaluate grid sensitivity at fixed states and after bounded tangent adjustments. Check contrasts and pressure assumptions.",
                                   metrics=metrics)))


if __name__=="__main__":
    run()
