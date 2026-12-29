"""Cool spots at a fixed joint atmosphere, profiled separately by visit."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import minimize_scalar

from forecast import ROOT,read
from miri import spectra
from observations import inputs
from transfer import tables
from transport import kernels,remove,continuum
from visits import BANDS,rebin


def local(band,model,law,interval,spots):
    """Translate the selected residual window to ppm on each reduction."""
    variants = [(key,*x) for key,_,x in tables(band)]
    if band=="MIRI":
        variants.extend(list(spectra())[1:])
    _,a,_,err = variants[0]
    w = a.mean(0)
    degree = BANDS[band][2]
    l = cholesky(kernels(err)[law],lower=True)
    select = (w>=interval[0])&(w<=interval[1])
    v = remove(solve_triangular(l,continuum(w,degree),lower=True),select.astype(float))
    h = solve_triangular(l.T,v)
    h /= sum(h[h>0.])
    row = dict(um=interval,spots={k:h@(m-model) for k,m in spots.items()})
    prior = read("reg"+band+"/predictions.npz")
    for key,e,y,s in variants:
        u = remove(continuum(e.mean(0),degree),h)
        u /= sum(u[u>0.])
        # Only changes in centering and interval edges use the forecast ensemble.
        delta = (u@rebin(prior,e).reshape(len(u),-1)-h@rebin(prior,a).reshape(len(h),-1))
        r = u@y-h@model
        row[key] = dict(residual=r,range=[r-max(delta),r-min(delta)],sd=np.sqrt(u@kernels(s)[law]@u))
    return row


def run(source):
    out = Path(os.environ["MCEG_RESULT"])
    fit = read(source+"/fits.npz")
    windows = json.loads((ROOT/"jointAudit/residuals.json").read_text())
    rows,metrics = {},{}
    for tag,law in (("columns_uniform","reported"),("correlated_uniform","correlated")):
        k = tag+"_"+str(int(fit[tag+"_best"][1]))
        depths = fit[k+"_y"]
        n = len(inputs()["wave"])
        for band in BANDS:
            prim = next(x for label,_,x in tables(band) if label=="primary")
            a = prim[0]
            m = depths[n:n+a.shape[1]]
            n += len(m)
            temps = [3400,4000]
            if band=="MIRI":
                d = read("miriStar/ratios.npz")
                np.testing.assert_allclose(d["w"],a.mean(0))
                ratio = d["ratio"][:,[list(d["temp"]).index(t) for t in temps]]
            else:
                d = read("reg"+band+"/predictions.npz")
                ratio = rebin(dict(edges=d["edges"],spectra=d["spots"]),a)
            for label,_,(e,y,s) in tables(band):
                if not np.array_equal(e,a):
                    continue
                name = k+"_"+band+"_"+label
                l = cholesky(kernels(s)[law],lower=True)
                def white(x):
                    return solve_triangular(l,x,lower=True)
                x = white(continuum(e.mean(0),BANDS[band][2]))
                def cost(model):
                    r = remove(x,white(y-model))
                    return r@r
                val = cost(m)
                row = rows[name] = dict(original=val)
                spots = {}
                for temp,maxfrac,r in zip(temps,[.1,.2],ratio.T):
                    sol = minimize_scalar(lambda f:cost(m/(1.+f*(r-1.))),bounds=(0.,maxfrac),method="bounded")
                    q,f = min((val,0.),(sol.fun,sol.x))
                    row[str(temp)] = dict(fraction=f,deviance=q,gain=val-q)
                    spots[str(temp)] = m/(1.+f*(r-1.))
                if label=="primary":
                    row["region"] = local(band,m,law,windows[tag]["regions"][band]["um"],spots)
                gain = max(row[str(t)]["gain"] for t in temps)
                metrics[name] = dict(value=gain,unit="chi2")
                print(name,round(val,2),[(t,round(row[str(t)]["fraction"],3),round(row[str(t)]["gain"],2)) for t in temps])
        assert n==len(depths)
    out.with_name("dilution.json").write_text(json.dumps(rows,indent=2))
    out.write_text(json.dumps(dict(summary="Spot filling-factor profiles with the same per-visit continuum. Only alternate spectra on identical intervals are compared.",metrics=metrics)))


if __name__=="__main__":
    run(sys.argv[1])
