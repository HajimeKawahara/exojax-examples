"""Use ExoJAX opacity tables for the additional CO and CO2 isotopologues."""
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from hapi import abundance
from detector import sample
from grid import ROOT, geometry, OpaDiffgrid
from model import load, composition
from observations import Observation, inputs, means, total, TARGETS
from retrieval import fit, forward, jacobian, BASE, index, output_metrics
from spectroscopy import line_model, MINOR, PRIMARY

TEMPS = np.array([300.,450.,580.,760.,1000.])
FRACTION = np.array([abundance(5,k) for k in (2,3)])


def partition(p,f,scale,masses,bulk=None):
    """Keep total CO and CO2 fixed. Scale the terrestrial minor fractions."""
    vmr = 10.**p[3:10,None]*f
    # The omitted rarer isotopes are held at their terrestrial proportions
    # within the split. Treat this small mass difference like the parent species.
    main = 1.-scale*(1.-jnp.asarray(PRIMARY))
    a = jnp.asarray(f).at[jnp.array([2,1])].multiply(main[:,None])
    # ExoMol CO strength is per molecule. HITRAN CO2 lines are preweighted.
    extra = (vmr[2]*FRACTION[0]*scale[0],vmr[2]*FRACTION[1]*scale[0],
             *(vmr[1]*scale[1] for _ in range(3)))
    return a,extra,composition(vmr,masses) if bulk is None else bulk


def load_iso(gradient=False):
    with np.load(ROOT/"responseA/detector.npz") as d:
        nu = d["nu"]
        start,weights = jnp.asarray(d["start"]),jnp.asarray(d["weights"])
    art = geometry(nu,48)
    minor = []
    for name in MINOR:
        table = OpaDiffgrid(line_model(name,nu),TEMPS,art.pressure)
        table.check_pressure_grid(art.pressure)
        minor.append(table)
        print("Table",name,flush=True)
    art,grid,trans,_ = load(gradient=gradient)
    masses = jnp.array([a.molmass for a in grid])

    def spectrum(p,f,scale=jnp.ones(2),bulk=None):
        a,extra,background = partition(p,f,scale,masses,bulk)
        t = (art.powerlaw_temperature(p[1]*1000.**p[12],p[12])
             if gradient else jnp.full_like(art.pressure,p[1]))
        terms = tuple((tab.xsmatrix(t),v) for tab,v in zip(minor,extra))
        return trans(p,a,extra=terms,bulk=background)

    def predict(p,f,scale=jnp.ones(2),bulk=None):
        return sample(start,weights,spectrum(p,f,scale,bulk))

    return art,grid,spectrum,predict


def run(released=None,support="matched"):
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    assert support in ("matched","all")
    obs = means(g,c) if released is None else Observation(np.load(ROOT/released/"released.npy"),c,g["wave"],
                                                          mask=g["use"] if support=="matched" else None)
    ref = dict(np.load(ROOT/"means/fits.npz"))
    curve = dict(np.load(ROOT/"curveMeans/profiles.npz"))
    change = dict(np.load(ROOT/"blend2/deltas.npz"))
    for field in ("_p","_free","_f"):
        ref["COcap"+field] = curve["CO_step_0.2"+field]
    _,_,_,predict = load_iso()
    fn = jax.jit(predict)
    native = Observation(np.zeros(len(c)),c,g["wave"])
    results = {}
    values = dict(cloud_bar=ref["cloud_bar"],pressure=ref["pressure"])
    for tag in ("uniform","COsector","CH4step","CH4power","CH4sector","COstep","COcap","color",
                "noCO","noCH4","noH2O","noCO2","noSO2","noH2S","noNH3","clear"):
        f,other = ref[tag+"_f"],ref.get(tag+"_other")
        def calculation(p,scale=np.ones(2),f=f,other=other):
            return forward(lambda p,a:fn(p,a,scale),f,other)(p)
        start = ref[tag+"_p"].copy()
        if tag+"_isotopes" in change:
            err = calculation(start)-ref[tag+"_y"]-change[tag+"_isotopes"]
            values[tag+"_interpolation"] = np.linalg.norm(native.white(err))
            print(tag,"minor interpolation norm",values[tag+"_interpolation"],flush=True)
        bounds = None
        if tag=="COcap":
            from model import LOW,HIGH
            hi = HIGH.copy()
            hi[5] = np.log10(.02)
            bounds = LOW,hi
        sol = fit(obs,calculation,start,ref[tag+"_free"],name=tag,bounds=bounds)
        if not sol.status:
            sol = fit(obs,calculation,sol.p,sol.free,name=tag+"_retry",bounds=bounds)
        sol.pack(values,tag)
        values[tag+"_f"] = f
        if other is not None:
            values[tag+"_other"] = other
        results[tag] = sol
        if tag in ("uniform","CH4step"):
            values[tag+"_native_jac"] = jacobian(calculation,sol.p,BASE)
            for gas in TARGETS:
                off = f.copy()
                off[index(gas)] = 0.
                values[tag+"_without_"+gas] = calculation(sol.p,f=off)
                values[tag+"_off_"+gas] = jacobian(lambda p:calculation(p,f=off),sol.p,BASE)
        np.savez(dest.with_name("fits.npz"),**values)
    for scale in ([0.,0.],[0.,1.],[1.,0.],[.5,.5],[2.,2.],[2.,1.],[1.,2.]):
        name = "ratio"+"-".join(map(str,scale))
        f = ref["uniform_f"]
        p = results["uniform"].p
        fun = lambda q:np.asarray(fn(q,f,np.array(scale)))
        values[name+"_change"] = fun(p)-results["uniform"].y
        sol = fit(obs,fun,p,BASE,name=name)
        sol.pack(values,name)
        results[name] = sol
    np.savez(dest.with_name("fits.npz"),**values)
    dest.write_text(json.dumps(dict(summary="Refitted physical profiles and isotope mixtures with fixed elemental gas fractions.",
                                   metrics=output_metrics(results))))


if __name__=="__main__":
    run(*sys.argv[1:])
