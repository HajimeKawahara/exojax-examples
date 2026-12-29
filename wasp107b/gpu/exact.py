"""Independent resolution checks with the ExoJAX PreMODIT teacher and exact boundaries."""
import gc
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from detector import matrix
from chemistry import BULK, redistribute, chemical_state, engine
from grid import ROOT, GASES, teacher, geometry, wavenumber_grid
from model import START, atmosphere, composition, gravity_jupiter, RJ, Rs
from observations import Conditional, TARGETS, inputs, target_mask, total, means, Observation
from retrieval import factors, index

SPECIES = tuple("CO2def" if name=="CO2" else name for name in GASES)


def extend(art, p, mu):
    """Move the opaque boundary to 10 bar, preserving the model radius at 1 bar."""
    n = art.nlayer//11
    assert art.nlayer == 11*n
    t = jnp.full_like(art.pressure,p[1])
    r1 = np.sqrt(p[0]*1.e-6)*p[11]*Rs

    def match(r):
        _, lower = art.atmosphere_height(t, mu, r, gravity_jupiter(r/RJ,p[10]))
        return float(r*lower[-1-n]/r1-1.)

    r10 = brentq(match, .6*r1, r1)
    out = p.copy()
    out[0] *= (r10/r1)**2
    return out


def profiles(press, pc, tag):
    if "_without_" in tag:
        model,gas = tag.split("_without_")
        f,other = profiles(press,pc,model)
        f[index(gas)] = 0.
        if other is not None:
            other[index(gas)] = 0.
        return f,other
    if tag.startswith("no"):
        return factors(press,tag[2:],"off"),None
    if tag=="COcap":
        tag = "COstep"
    for gas in TARGETS:
        if tag.startswith(gas):
            mode = tag[len(gas):]
            if mode == "sector":
                return factors(press),factors(press,gas,"poor")
            return factors(press, gas, mode, pc*(.2 if mode=="step" else 1.)),None
    return factors(press),None


def sulfur(state, pressure):
    fc = engine()
    z,co,lf,_ = state[-4:]
    values,valid,_ = chemical_state(fc,np.asarray(fc.getElementAbundances()),z,co,
                                  np.full(len(pressure),state[1]),np.log10(pressure))
    assert valid.all()
    n = redistribute(values,lf)
    p = START.copy()
    p[BULK] = state[:len(BULK)]
    p[3:10] = 0.
    return p,n[:7],(n[-1],n[7],n[8])


def compare(nu, art, species, states, pc, g, extend_bottom=False, mode=1, isotope=False,opacity=None):
    """Process one species at a time to limit CUDA memory for the fine checks."""
    start = time.monotonic()
    response = matrix(nu,g) if g is not None else None
    temps = sorted(set(p[1] for p in states.values()))
    tables = {t:[] for t in temps}
    masses = []
    minor = ()
    if isotope:
        from isotopes import MINOR, line_model, partition
        minor = MINOR
    for gas in species+minor:
        if opacity is None:
            opa = line_model(gas,nu) if gas in minor else teacher(gas,nu,mode=mode)
        else:
            opa = opacity(gas,nu)
        if gas in species:
            masses.append(opa.molmass)
        for t in temps:
            xs = np.empty((art.nlayer,len(nu)))
            chunk = 22 if art.nlayer>132 else art.nlayer
            for first in range(0,art.nlayer,chunk):
                rows = slice(first,first+chunk)
                pressure = art.pressure[rows]
                xs[rows] = opa.xsmatrix(jnp.full_like(pressure,t),pressure)
            tables[t].append(xs)
        print(gas,"direct",round(time.monotonic()-start,1),flush=True)
        del opa
        gc.collect()
    parts = {}
    for tag,p in states.items():
        f,other = profiles(np.asarray(art.pressure),pc,tag)
        bulk = None
        if tag.startswith("sulfur"):
            p,f,bulk = sulfur(p,art.pressure)
        if len(species) != len(GASES):
            f = f[:len(species)]
        def one(a):
            q = p
            if extend_bottom:
                mu = (composition(10.**p[3:3+len(species),None]*a, jnp.asarray(masses))[0]
                      if bulk is None else bulk[0])
                q = extend(art,p,mu)
            if isotope:
                main,extra,background = partition(p,a,np.ones(2),jnp.asarray(masses),bulk)
                return q,main,background,extra
            return q,a,bulk,()
        parts[tag] = [one(f)] if other is None else [one(f),one(other)]
    high = {tag:np.empty(len(nu)) for tag in states}
    width = len(nu)//8 if art.nlayer>132 else len(nu)//(2 if isotope else 1)
    for first in range(0,len(nu),width):
        band = slice(first,first+width)
        local = art
        if width<len(nu):
            local = (geometry(nu[band],art.nlayer,top=1.e-10,bottom=10.) if extend_bottom
                     else geometry(nu[band],art.nlayer))
        np.testing.assert_array_equal(local.pressure,art.pressure)
        trans = jax.jit(atmosphere(local,[Mass(m) for m in masses]))
        for tag,terms in parts.items():
            xs = tuple(jnp.asarray(x[:,band]) for x in tables[states[tag][1]])
            n = len(species)
            y = [np.asarray(trans(q,a,xs[:n],tuple(zip(xs[n:],v)),b)) for q,a,b,v in terms]
            high[tag][band] = y[0] if len(y)==1 else (y[0]+2.*y[1])/3.
            del xs
        print(first,"transmission",round(time.monotonic()-start,1),flush=True)
    if response is None:
        return high
    if isotope and art.nlayer in (132,264):
        out = Path(os.environ["MCEG_RESULT"])
        np.savez(out.with_name("spectra.npz"),nu=nu,**high)
    return {tag:response@y for tag,y in high.items()}


class Mass:
    def __init__(self, value):
        self.molmass = value


def diagnostics(g, predictions, ref):
    cov = total(g)
    native = Observation(np.zeros(len(cov)),cov,g["wave"])
    binned = means(g,cov)
    targets = {k:Conditional(g,cov,target_mask(g,k)) for k in TARGETS}
    report = {}
    for key,y in predictions.items():
        change = y-ref[key]
        w = native.white(change)
        a = native.white(np.ones(len(cov)))
        offset = a @ w / (a @ a)
        record = dict(max_ppm=float(abs(change).max()), median_ppm=float(np.median(change)),
                      native=float(np.linalg.norm(w)), profiled=float(np.linalg.norm(w-offset*a)),
                      bins=float(np.linalg.norm(binned.white(binned.observe(change)))))
        for gas,s in targets.items():
            record[gas] = float(np.linalg.norm(s.white(s.project(change))))
        report[key] = record
        print(key,record,flush=True)
    return report


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    config = sys.argv[1]
    isotope = config.endswith("Iso")
    if config == "synthetic":
        tags = ["reference"]
        p = START.copy()
        p[0],p[3],p[4] = 16900.,-3.,-6.
        states = {"reference":p}
        species,pc = ("CO","CH4"),.001
    else:
        data = dict(np.load(ROOT/sys.argv[2]/"fits.npz"))
        tags = sys.argv[3:]
        if any(key.startswith("sulfur") for key in tags):
            data.update(np.load(ROOT/"localChem/chemistry.npz"))
            if isotope:
                data["sulfurColor_y"] += np.load(ROOT/"blend2/deltas.npz")["sulfurColor_isotopes"]
        if "COcap" in tags and "COcap_p" not in data:
            profile = dict(np.load(ROOT/"curveMeans/profiles.npz"))
            for field in ("_p","_y"):
                data["COcap"+field] = profile["CO_step_0.2"+field]
        for key in tags:
            if "_without_" in key:
                data[key+"_p"] = data[key.split("_without_")[0]+"_p"]
                data[key+"_y"] = data[key]
        pc = float(data["cloud_bar"])
        species = SPECIES
        states = {key:data[key+"_p"] for key in tags}
    double = config.startswith("super")
    fine = config.startswith("fine") or config=="synthetic" or double
    nx = 4194304 if double else (2097152 if fine else 1048576)
    nu = wavenumber_grid(1860.,3700.,nx,xsmode="premodit")[0]
    nl = 264 if double else 132
    art = geometry(nu,nl,top=1.e-10,bottom=10.) if fine else geometry(nu,48)
    y = compare(nu,art,species,states,pc,g,fine,mode=2 if config.startswith("order2") else 1,isotope=isotope)
    if config == "synthetic":
        nu = wavenumber_grid(1860.,3700.,1048576,xsmode="premodit")[0]
        ref = compare(nu,geometry(nu,48),species,states,pc,g)
    elif double:
        ref = dict(np.load(ROOT/config[5:]/"depths.npz"))
    else:
        ref = {key:data[key+"_y"] for key in tags}
    info = diagnostics(g,y,ref)
    np.savez(dest.with_name("depths.npz"),**y)
    dest.with_name("check.json").write_text(json.dumps(info,indent=2))
    dest.write_text(json.dumps(dict(
        summary="Compared direct ExoJAX transmission at matched radii. Evaluate the numerical budget.",
        metrics={key:dict(value=info[key]["native"],unit="noise norm") for key in tags})))


if __name__=="__main__":
    run()
