"""Atmospheric model selection using only the 528 admitted G395H means."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from exojax.rt.chord import chord_geometric_matrix, chord_optical_depth

from model import (load, GASES, NAMES, START, composition, gravity_jupiter,
                   layer_optical_depth_cloudgeo, RJ, Rs)
from observations import TARGETS, inputs, means, total
from retrieval import fit, factors, forward, output_metrics, index, BASE, FIVE


def cloud_pressure(art, grid, p):
    """Pressure of unit slant optical depth for the reference grey cloud at 4 um."""
    radius = np.sqrt(p[0]*1.e-6)*p[11]*Rs
    g = gravity_jupiter(radius/RJ, p[10])
    mu = composition(10.**p[3:10], jnp.array([a.molmass for a in grid]))[0]
    t = jnp.full_like(art.pressure, p[1])
    mu = jnp.full_like(t, mu)
    h, r = art.atmosphere_height(t, mu, radius, g)
    gl = art.gravity_profile(t, mu, radius, g)[:,0]
    tau = layer_optical_depth_cloudgeo(art.dParr, 3., 10.**p[2], 1.e-3, 1.5, gl)
    slant = chord_optical_depth(chord_geometric_matrix(h,r), tau[:,None])[:,0]
    return float(np.exp(np.interp(0.,np.log(slant),np.log(art.pressure))))


def shifted(p, **params):
    x = p.copy()
    for name, value in params.items():
        x[NAMES.index(name)] = value
    return x


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    obs = means(g, total(g))
    flat = np.ones(len(obs.data))
    depth = (flat @ obs.solve(obs.data))/(flat @ obs.solve(flat))
    flat_chi = float(np.sum(obs.residual(np.full(len(g["wave"]),depth))**2))
    print("Flat", depth, flat_chi, flush=True)
    art, grid, high, predict = load()
    press = np.asarray(art.pressure)
    engine, spectrum = jax.jit(predict), jax.jit(high)
    ones = factors(press)
    values = dict(pressure=press, flat=flat_chi, names=NAMES)
    spectra = {}
    results = {}

    def save(name, result, f, other=None):
        result.pack(values, name)
        values[name+"_f"] = f
        if other is not None:
            values[name+"_other"] = other
        results[name] = result
        np.savez(dest.with_name("fits.npz"), **values)
        return result

    def solve(name, p, active=BASE, f=ones, other=None, **opts):
        func = forward(engine, f, other)
        sol = fit(obs, func, p, active, name=name, **opts)
        return save(name, sol, f, other)

    def record(name):
        p = results[name].p
        f = values[name+"_f"]
        fn = forward(spectrum, f, values.get(name+"_other"))
        spectra[name] = fn(p)
        for gas in TARGETS:
            off = f.copy()
            off[index(gas)] = 0.
            other = values.get(name+"_other")
            if other is not None:
                other = other.copy()
                other[index(gas)] = 0.
            spectra[name+"_without_"+gas] = forward(spectrum,off,other)(p)
            values[name+"_without_"+gas] = forward(engine,off,other)(p)

    fid = shifted(START, NH3=-12., H2S=-12.)
    fid[0] += 20600.-np.median(forward(engine,ones)(fid))
    print("Initial depth corrected", fid[0], flush=True)
    starts = [
        fid,
        shifted(fid, depth_1bar_ppm=18200., T_mbar_K=435., log_cloud_mmr=-5.5, H2O=-2.7, CO2=-4., CO=-4.),
        shifted(fid, depth_1bar_ppm=16600., T_mbar_K=850., log_cloud_mmr=-3.5, H2O=-1.45, CO2=-2.7, CO=-2.3)
    ]
    five = [solve("start"+str(i), p, FIVE) for i,p in enumerate(starts)]
    best5 = min(five,key=lambda f:f.cost)
    save("five",best5,ones)
    mix = [solve("mix"+str(i),shifted(best5.p, NH3=n, H2S=s)) for i,(n,s) in
           enumerate(((-6.,-5.),(-8.,-7.),(-4.,-3.)))]
    best = min(mix,key=lambda f:f.cost)
    save("uniform",best,ones)
    record("uniform")
    record("five")
    p = best.p
    pc = cloud_pressure(art,grid,p)
    values["cloud_bar"] = pc
    print("Unit slant grey cloud pressure", pc, flush=True)

    for gas in GASES:
        k = NAMES.index(gas)
        start = shifted(p, **{gas:-12.})
        solve("no"+gas, start, tuple(i for i in BASE if i!=k), factors(press,gas,"off"))
    solve("two", shifted(p, **{gas:-12. for gas in GASES[2:]}), (0,1,2,3,4,10,11))
    solve("clear", shifted(p,log_cloud_mmr=-30.), tuple(i for i in BASE if i!=2))
    solve("color",p,BASE+(14,))
    solve("steep", shifted(p,cloud_power=1.), BASE+(13,))
    record("color")
    record("steep")
    for gas in TARGETS:
        for mode in ("step","power","sector"):
            f, other = ones,None
            if mode == "sector":
                other = factors(press,gas,"poor")
            else:
                f = factors(press,gas,mode,pc*(.2 if mode=="step" else 1.))
            name = gas+mode
            q = p.copy()
            q[NAMES.index(gas)] += .7
            sol = solve(name,q,BASE,f,other)
            if sol.status == 0 or sol.cost > best.cost+4.:
                alt = solve(name+"2",p,BASE,f,other)
                if alt.cost < sol.cost:
                    save(name, alt, f, other)
            record(name)
    np.savez(dest.with_name("fits.npz"),**values)
    np.savez(dest.with_name("spectra.npz"),**spectra)
    metrics = output_metrics(results)
    metrics.update(flat=dict(value=flat_chi,unit="chi2"),cloud_bar=dict(value=pc,unit="bar"))
    dest.write_text(json.dumps(dict(
        summary="Compared compressed gas, cloud and profile fits. Challenge the leading forecasts and check convergence.",
        metrics=metrics)))


if __name__=="__main__":
    run()
