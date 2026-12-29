"""Atmospheric, noise and instrument refits on a single extraction."""
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from detector import response, sample, star
from grid import ROOT
from model import atmosphere, HIGH, LOW, load
from observations import inputs, matched, means, Observation, total
from retrieval import fit, forward, output_metrics, BASE

VARIANTS = ("base","formal","broad","ld","correlated","diagonal","narrow")


def observation(g, y, name):
    controls = {"fixed":0.,"floating":1500.}
    step = controls.get(name,150.)
    cov = total(g,name if name in VARIANTS else "base",step)
    bins,cols = matched(g,.99 if name=="strict" else 0.)
    if name=="guard":
        bins &= g["b"] @ g["guard"] == 0
        cols = g["use"] & ~g["guard"]
    if y is None:
        return means(g,cov,bins)
    return Observation(y,cov,g["wave"],mask=cols if name!="all" else None)


def spot_factor(nu):
    def photons(temp):
        wave,flux = star(temp)
        return np.interp(1.e4/nu,wave,flux)
    with np.load(ROOT/"responseA/detector.npz") as det:
        return np.asarray(sample(det["start"],det["weights"],photons(4000)/photons(4400)))


def fractional(fn, spot=None):
    # Reuse the color coordinate as the fraction, with a grey atmosphere.
    def mix(p):
        q = p.copy()
        q[14] = 0.
        a = fn(q)
        if spot is not None:
            return a/(1.+p[14]*(spot-1.))
        q[2] = -30.
        return (1.-p[14])*a+p[14]*fn(q)
    return mix


def run(training, released=None):
    dest = Path(os.environ["MCEG_RESULT"])
    ref = dict(np.load(ROOT/training/"fits.npz"))
    g = inputs()
    y = None if released is None else np.load(ROOT/released/"released.npy")
    art,grid,high,predict = load()
    engine = jax.jit(predict)
    hi = jax.jit(high)
    f = ref["uniform_f"]
    uniform = forward(engine,f)
    obs = observation(g,y,"base")
    nu = np.asarray(art.nu_grid)
    values,results = {},{}
    def save(key,sol):
        results[key] = sol
        sol.pack(values,key)
        np.savez(dest.with_name("fits.npz"),**values)

    p = ref["uniform_p"]
    save("base",fit(obs,uniform,p,name="base"))
    p = results["base"].p
    for name in (*VARIANTS[1:],"guard","fixed","floating","strict")+(("all",) if y is not None else ()):
        save(name,fit(observation(g,y,name),uniform,p,name=name))
    for name in ("spot","partial"):
        low,highs = LOW.copy(),HIGH.copy()
        low[14],highs[14] = 0.,.2 if name=="spot" else .9
        fn = fractional(uniform,spot_factor(nu) if name=="spot" else None)
        q = p.copy()
        q[14] = .03
        save(name,fit(obs,fn,q,BASE+(14,),name=name,bounds=(low,highs)))
    if y is not None:
        for key,slot in (("color",14),("steep",13)):
            save(key,fit(obs,uniform,ref[key+"_p"],BASE+(slot,),name=key))
    trans = atmosphere(art,grid,gradient=True)
    with np.load(ROOT/"responseA/detector.npz") as k:
        start,weights = jnp.asarray(k["start"]),jnp.asarray(k["weights"])
    vary = jax.jit(lambda q: sample(start,weights,trans(q,f)))
    np.testing.assert_allclose(vary(p),uniform(p),atol=1.e-5,rtol=0.)
    for name,alpha in (("gradient",.01),("inversion",-.03)):
        q = p.copy()
        q[12] = alpha
        save(name,fit(obs,lambda x:np.asarray(vary(x)),q,BASE+(12,),name=name))

    # Fit the stellar dilution control and wavelength calibration variations.
    other = jax.jit(lambda q,s,k:sample(s,k,high(q,f)))
    values["base_high"] = np.asarray(hi(p,f))
    for name in ("smooth","full","outside","quarter","cool","hot","plus","minus",
                 "wide","narrow","static","red","blue"):
        a,w = response(nu,g,variant=name)
        s,k = jnp.asarray(a),jnp.asarray(w)
        def fn(q,s=s,k=k):
            return np.asarray(other(q,s,k))
        key = "ip_"+name
        values[key+"_change"] = fn(p)-results["base"].y
        save(key,fit(obs,fn,p,name=key))
        del fn,s,k
    dest.write_text(json.dumps(dict(summary="Calibration, noise, temperature, spot and cloud refits completed. Review stability.",
                                    metrics=output_metrics(results))))


if __name__=="__main__":
    run(*sys.argv[1:])
