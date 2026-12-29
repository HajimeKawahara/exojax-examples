"""Test observability of a methane reservoir at fixed radius above it."""
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from detail import conditional
from errors import selected
from marginal import Atmosphere
from model import composition, gravity_jupiter, RJ, Rs, layer_optical_depth_cloudgeo
from opacity import GASES
from orthogonal import clean
from pairs import power, required
from planet import manifest
from solve import activity, best, contamination
from passbands import U


def deck(engine):
    # Same conversion of unit mass to ExoJAX optical depth as for Mie grains.
    layers = []
    for art in engine.arts:
        one = jnp.ones_like(art.pressure)
        geo = layer_optical_depth_cloudgeo(art.dParr,3.,one,1.e-3,1.5,one)
        xs = jnp.ones(1)
        ratio = geo/art.opacity_profile_xs(xs,one,one,one)[:,0]
        test = jnp.linspace(150.,300.,len(one))
        mu = jnp.linspace(2.,3.,len(one))
        np.testing.assert_allclose(art.opacity_profile_xs(xs,mu*ratio,mu,test)[:,0],
            layer_optical_depth_cloudgeo(art.dParr,3.,one,1.e-3,1.5,test),rtol=1.e-10)
        layers.append(((xs,ratio),))
    return tuple(layers)


def evaluate(atm,tag,law,obs,op,w,cuts,abundances,loading,ip):
    src,key = tag.split("/")
    s = best(src,"noise"+law+"-full"+key)
    p = s.p.copy()
    assert p[20]<-20 and not p[21] and not p[12]
    model,art = atm.engine,atm.engine.arts[0]
    tables,lines,mass = atm.load(int(p[1]))
    with np.load(U/ip/"stellar.npz") as file:
        c = file["ratios"][:,list(file["temp"]).index(3400)]-1.
    f = p[15:20][activity(3400)[0]]
    star = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
    if ip=="uIP":
        np.testing.assert_allclose(star,contamination(p,3400),rtol=0.,atol=1.e-12)
    grains = deck(model)
    pressure = model.pressure
    trace = jnp.full((1,len(pressure)),10.**p[22])
    masses = np.array([[manifest(j,"grid")["files"][k]["mass"] for k in GASES[:7]]
                       for j in model.jobs])
    full = selected(law+"-full")
    ix = full.ix["G395H"][obs.mask]
    @jax.jit
    def radii(area,vmr,weights):
        mu = composition(jnp.vstack((vmr,trace)),jnp.r_[weights,mass])[0]
        r = jnp.sqrt(area*1.e-6)*p[11]*Rs
        g = gravity_jupiter(r/RJ,p[10])
        return art.atmosphere_height(jnp.full_like(mu,p[1]),mu,r,g)[1]*r
    def spectrum(q,f,dust=None):
        return star*np.asarray(model.model(q[:15],f,tables,(lines,trace,mass),dust))

    initial = spectrum(p,atm.profile)
    if model.jobs[0]=="uMidGrid":
        np.testing.assert_allclose(initial,s.y,atol=1.e-5,rtol=0.)
    base = full.residual(initial)
    original = 10.**p[3:10,None]*atm.profile
    anchor = np.stack([radii(p[0],original,m) for m in masses])
    def signal(y):
        change = y-initial
        r = full.residual(y)
        d = np.linalg.norm(r-base)
        v = change[ix]
        u = [np.linalg.norm(h@v) for h in (op.bin_operator,op.T)]
        np.testing.assert_allclose(np.linalg.norm(u),np.linalg.norm(obs.white(v)),atol=1.e-7)
        return dict(distance=d,means=u[0],detail=u[1],peak=np.max(abs(full.observe(change))),
            by_visit={k:np.linalg.norm((r-base)[i]) for k,i in full.rows.items()},
            delta=r@r-base@base,z=w@(obs.data-y[ix]),power=power(d),sd_ratio=d/required(.01))
    results = {}
    for cut in cuts:
        altered = pressure>cut*1.e-6
        k = np.flatnonzero(altered)[0]-1
        assert k>0
        def aerosol(level):
            return (grains,(jnp.array(level*altered),)) if level else None
        controls = {level:spectrum(p,atm.profile,aerosol(level)) for level in loading if level}
        for target in abundances:
            q = p.copy()
            q[6] = np.log10(target*1.e-6)
            f = atm.profile.at[3].set(jnp.where(altered,1.,10.**(p[6]-q[6])))
            vmr = 10.**q[3:10,None]*f
            np.testing.assert_allclose(vmr[:,:k+1],original[:,:k+1],atol=1.e-15)
            bottom = signal(spectrum(q,f))
            q[0] = brentq(lambda x:float(radii(x,vmr,masses[0])[k]-anchor[0,k]),
                           .98*p[0],1.02*p[0],xtol=1.e-10)
            assert 6000.<q[0]<21600.
            heights = np.stack([radii(q[0],vmr,m) for m in masses])
            error = np.max(abs(heights[:,:k+1]-anchor[:,:k+1]))
            assert error<.1
            matched = spectrum(q,f)
            clouds = {}
            previous = None
            for level,case in controls.items():
                high = spectrum(q,f,aerosol(level))
                clouds[level] = dict(control=signal(case),changed=signal(high),
                     distance=np.linalg.norm(full.residual(case)-full.residual(high)),
                     peak=np.max(abs(full.observe(high-case))))
                if previous is not None:
                    clouds[level]["drift"] = max(np.max(abs(case-previous[0])),
                                                  np.max(abs(high-previous[1])))
                previous = case,high
            results[f"{cut}/{target}"] = dict(boundary=float(art.pressure_boundary[k+1])*1.e6,
                  shift=q[0]-p[0],mismatch_cm=error,bottom=bottom,same=signal(matched),decks=clouds)
        print(tag,cut,k,flush=True)
    return dict(original=signal(initial),reference=s.cost,rows=results,
                grid_change=np.linalg.norm(base-full.residual(s.y)))


def run(grid,cuts,values,dust,*members):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    w = clean(obs,op)[1][3]
    ip = "uIP"+{"Grid":"","FineOther":"Fine"}.get(grid,grid)
    atm = Atmosphere(grid,limit=1,response=ip)
    records = {}
    parse = lambda s:list(map(float,s.split(",")))
    for label in members:
        law,tag = label.split(":",1)
        records[label] = evaluate(atm,tag,law,obs,op,w,*map(parse,(cuts,values,dust)),ip)
        out.with_name("hidden.json").write_text(json.dumps(records))
    out.write_text(json.dumps(dict(summary="Fixed deep changes, with and without adjustment of the base area to keep the upper radius fixed. Conditional visibility only.")))


if __name__=="__main__":
    run(*sys.argv[1:])
