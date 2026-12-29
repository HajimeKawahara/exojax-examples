"""Transmission checks with alternative ExoJAX spectroscopy at fixed physical states."""
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from hapi import abundance

from detector import sample
from exact import SPECIES, sulfur
from grid import ROOT, MDBMeta, MDBSnapshot, Lines, OpaDiffgrid, OpaPremodit, geometry, snapshot, teacher
from model import atmosphere, composition
from observations import Conditional, Observation, inputs, target_mask, total, TARGETS
from retrieval import index

# HAPI terrestrial fractions. HITRAN line strengths already include isotopic abundance.
PRIMARY = np.array([abundance(5,1),abundance(2,1)])
MINOR = ("13CO","C18O","CO22","CO23","CO24")
TRACE = ("HCN","OCS","C2H2")


def hitran(name):
    f = dict(np.load(ROOT/"trace"/(name+".npz")))
    return MDBSnapshot(MDBMeta(str(f["dbtype"]),float(f["molmass"]),f["T_gQT"],f["gQT"]),
                       Lines(f["nu_lines"],f["elower"],f["line_strength_ref_original"]),
                       **{k:f[k] for k in ("isotope","gamma_air","n_air","uniqiso")})


def line_model(name,nu,width=None):
    snap = hitran(name) if name in MINOR[2:]+TRACE else snapshot(name,nu[0],nu[-1])
    return OpaPremodit.from_snapshot(snap,nu,auto_trange=(300.,1000.),diffmode=1,
           broadening_resolution=dict(mode="single",value=width),profile_kernel="real_space")


def fixed_tables(art, states):
    def restore(name):
        tab = OpaDiffgrid.from_saved_opa(str(ROOT/("a"+name)/"opa.npz"))
        tab.check_pressure_grid(art.pressure)
        np.testing.assert_array_equal(tab.nu_grid,art.nu_grid)
        xs = {key:np.array(tab.xsmatrix(jnp.full_like(art.pressure,p[1])))
              for key,(p,_,_,_) in states.items()}
        print("Ready",name,flush=True)
        return tab.molmass,xs
    with ThreadPoolExecutor(max_workers=3) as pool:
        tables = list(pool.map(restore,SPECIES))
    return [SimpleNamespace(molmass=m) for m,_ in tables],{k:[v[k] for m,v in tables] for k in states}


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    data = dict(np.load(ROOT/"means/fits.npz"))
    chem = dict(np.load(ROOT/"localChem/chemistry.npz"))
    det = dict(np.load(ROOT/"responseA/detector.npz"))
    nu = det["nu"]
    start,kernel = jnp.asarray(det["start"]),jnp.asarray(det["weights"])
    art = geometry(nu,48)
    g = inputs()
    c = total(g)
    obs = Observation(np.zeros(len(c)),c,g["wave"])
    regions = {gas:Conditional(g,c,target_mask(g,gas)) for gas in TARGETS}
    states = {k:(data[k+"_p"],data[k+"_f"],data.get(k+"_other"),None)
              for k in ("uniform","COstep","CH4step","COsector","CH4sector","color")}
    p,f,bulk = sulfur(chem["sulfurColor_p"],art.pressure)
    states["sulfurColor"] = p,f,None,bulk
    data["sulfurColor_y"] = chem["sulfurColor_y"]
    gases,tables = fixed_tables(art,states)
    gc.collect()
    calc = jax.jit(atmosphere(art,gases))
    masses = jnp.asarray([g.molmass for g in gases])
    project = jax.jit(lambda y:sample(start,kernel,y))
    records,values = {},{}
    lo,hi = np.searchsorted(nu,[2900.0001,3199.9999])
    band = slice(lo,hi-(hi-lo)%2)
    mm = teacher("MM",nu[band])
    local = jax.jit(atmosphere(geometry(nu[band],48),gases))
    minor = {name:line_model(name,nu) for name in MINOR}
    for key,(p,f,other,bulk) in states.items():
        temp = jnp.full_like(art.pressure,p[1])
        xs = [jnp.asarray(v) for v in tables.pop(key)]
        def line(opa):
            return opa.xsmatrix(temp,art.pressure)
        def depth(base,alt=None,isotopes=None,trace=None):
            def one(profiles):
                a = profiles.copy()
                vmr = 10.**p[3:10,None]*a
                extra = []
                composition_state = bulk
                if isotopes:
                    composition_state = composition_state or composition(vmr,masses)
                    a[[2,1]] *= PRIMARY[:,None]
                    extra.extend((isotopes[name],vmr[2]*abundance(5,j)) for j,name in enumerate(MINOR[:2],2))
                    extra.extend((isotopes[name],vmr[1]) for name in MINOR[2:])
                if trace is not None:
                    x,mass,q = trace
                    tr = np.full(len(temp),q)
                    extra.append((x,tr))
                    composition_state = composition(np.vstack([vmr,tr]),jnp.append(masses,mass))
                return (local if alt is not None else calc)(p,a,base if alt is None else alt,
                                                           tuple(extra),composition_state)
            return one(f) if other is None else (one(f)+2.*one(other))/3.

        y = depth(xs)
        ref = np.array(project(y))
        np.testing.assert_allclose(ref,data[key+"_y"],rtol=0.,atol=1.e-5)
        def change(tag,high):
            diff = np.array(project(high))-ref
            name = key+"_"+tag
            values[name] = diff
            records[name] = row = dict(norm=float(np.linalg.norm(obs.white(diff))),max_ppm=float(abs(diff).max()))
            row.update({gas:float(np.linalg.norm(a.white(a.project(diff)))) for gas,a in regions.items()})
            print(name,{k:round(v,4) for k,v in row.items()},flush=True)
        alternate = [a[:,band] for a in xs]
        alternate[index("CH4")] = line(mm)
        change("MM",y.at[band].set(depth(xs,alternate)))
        change("isotopes",depth(xs,isotopes={k:line(v) for k,v in minor.items()}))
        if key=="uniform":
            for name in TRACE:
                opa = line_model(name,nu)
                matrix = line(opa)
                for n in (8,6,4):
                    change(name+str(n),depth(xs,trace=(matrix,opa.molmass,10.**-n)))
            for name in ("CO","CH4","H2O"):
                alt = xs.copy()
                alt[index(name)] = line(teacher(name,nu,broad="minmax"))
                change("broad_"+name,depth(alt))
            for width in (.0653,.1496):
                alt = xs.copy()
                alt[1] = line(line_model("CO2def",nu,[width,.58]))
                change("width_"+str(width),depth(alt))
        np.savez(dest.with_name("deltas.npz"),**values)
    dest.with_name("changes.json").write_text(json.dumps(records,indent=2))
    dest.write_text(json.dumps(dict(
        summary="Alternative line lists, width prescriptions, minor isotopologues and blends tested in transmission.",
        metrics={k:dict(value=r["norm"],unit="noise norm") for k,r in records.items()})))


if __name__=="__main__":
    run()
