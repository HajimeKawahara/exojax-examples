"""Nonlinear abundance-ratio profiles on the native, compressed and Fig. 2 spectra."""
import json
import os
from pathlib import Path

import jax
import numpy as np

from curves import SING, trace
from detector import response, sample
from forecast import read
from isotopes import load_iso
from model import HIGH, LOW
from observations import inputs, means, Observation, total
from refits import extraction
from retrieval import BASE, fit, forward


def profile(obs,fn,best,i,j):
    center = best.p[i]-best.p[j]
    rows = [[center,best.cost,best.status,best.optimality]]
    free = tuple(k for k in BASE if k!=i)
    for sign in (-1,1):
        p = best.p.copy()
        p[i] = LOW[i]
        for h in (.15,.3,.5,.75,1.,1.35,1.8,2.4,3.,4.,5.,6.,7.):
            d = center+h*sign
            def calc(x):
                q = x.copy()
                q[i] = q[j]+d
                return fn(q)
            lo,hi = LOW.copy(),HIGH.copy()
            lo[j] = max(lo[j],lo[i]-d)
            hi[j] = min(hi[j],hi[i]-d)
            if lo[j]>=hi[j]:
                break
            trial = fit(obs,calc,p,free,name=f"ratio{i}_{d:.3f}",bounds=(lo,hi))
            p = trial.p
            assert 10.**(p[j]+d)+np.sum(10.**p[3:10])<.75
            rows.append([d,trial.cost,trial.status,trial.optimality])
            if trial.cost>best.cost+6.:
                break
    return np.array(sorted(rows))


def run():
    dst = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    y = np.load(dst.parent.parent/"score/released.npy")
    data = read("singData/public.npz")
    samples = {"isoMeans":means(g,c),"isoNative":Observation(y,c,g["wave"],mask=g["use"]),
               "singFits":extraction(data,"sing")}
    art,_,high,predict = load_iso()
    f = read("isoMeans/fits.npz")["uniform_f"]
    fn = forward(jax.jit(predict),f)
    a,w = response(np.asarray(art.nu_grid),g,public=(data["wave"],data["width"]),order=16)
    public = jax.jit(lambda p,x,s:sample(x,s,high(p,f)))
    values,metrics = {},{}
    for source,obs in samples.items():
        fits = read(source+"/fits.npz")
        key = "uniform" if source!="singFits" else "sing_uniform"
        if source=="singFits":
            fn = lambda p:np.asarray(public(p,a,w))
        np.testing.assert_allclose(fn(fits[key+"_p"]),fits[key+"_y"],atol=1.e-5,rtol=0.)
        sol = fit(obs,fn,fits[key+"_p"],name=source+"_uniform")
        for label,i,j in (("CO_CO2",5,4),("CH4_H2O",6,3)):
            k = source+"_"+label
            values[k] = profile(obs,fn,sol,i,j)
            metrics[k] = dict(value=float(sol.p[i]-sol.p[j]),unit="dex")
            np.savez(dst.with_name("profiles.npz"),**values)
        if source=="singFits":
            sol.pack(values,"reference")
            values.update(trace(obs,fn,sol,("T_mbar_K",*SING)))
            np.savez(dst.with_name("profiles.npz"),**values)
    dst.write_text(json.dumps(dict(summary="Approximate nonlinear profile support for gas ratios and for the Fig. 2 spectrum.",
                                   metrics=metrics)))


if __name__=="__main__":
    run()
