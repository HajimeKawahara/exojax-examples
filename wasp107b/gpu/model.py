"""ExoJAX transmission model. Pressures are in bar and transit depths in ppm."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from exojax.database import CdbCIA
from exojax.atm.simple_clouds import powerlaw_clouds
from exojax.opacity import OpaCIA, OpaDiffgrid, OpaRayleigh
from exojax.rt.layeropacity import layer_optical_depth_cloudgeo
from exojax.utils.astrofunc import gravity_jupiter
from exojax.utils.constants import RJ, Rs

from detector import sample
from grid import GASES, ROOT, geometry

CIA = Path.home() / "exojax_save2609/src/exojax/spec/.database"
NAMES = ("depth_1bar_ppm", "T_mbar_K", "log_cloud_mmr", *GASES, "M_J", "R_sun", "alpha_T", "cloud_power", "color")
START = np.array([18200., 620., -4.5, -2., -3.5, -3., -6., -5., -7., -6., .096, .67, 0., 0., 0.])
LOW = np.array([6000., 300., -11., *[-12.]*7, .071, .57, -.10, 0., -5.])
HIGH = np.array([21600., 1000., -1.7, *[-.5]*7, .121, .77, .10, 5., 6.])
SCALE = np.array([1000., 150., 1., *[1.]*7, .005, .02, .03, 1., 1.])


@lru_cache
def cia(name,lo=1830.,hi=3770.):
    return CdbCIA(str(CIA / (name+"_2011.cia")), [lo, hi])


def composition(vmr, masses):
    remaining = 1. - vmr.sum(0)
    h2, he = .8547*remaining, .1453*remaining
    mu = h2*2.01588 + he*4.0026 + masses @ vmr
    return mu, h2, he


def atmosphere(art, opas, gradient=False):
    """Return a function of the atmospheric state and layer abundance factors."""
    nu = art.nu_grid
    pressure = jnp.asarray(art.pressure)
    art.change_temperature_range(300., 1000.)
    mass = jnp.array([opa.molmass for opa in opas])
    lo,hi = min(1830.,float(nu[0])-5.),max(3770.,float(nu[-1])+5.)
    cia_ops = [OpaCIA(cia(name,lo,hi), nu) for name in ("H2-H2", "H2-He")]
    scattering = [OpaRayleigh(nu, name).xsvector() for name in ("H2", "He")]

    def transit(p, factors, cross_sections=None, extra=(), bulk=None):
        radius = jnp.sqrt(p[0]*1.e-6) * p[11]*Rs
        g0 = gravity_jupiter(radius/RJ, p[10])
        if gradient:
            t = art.powerlaw_temperature(p[1]*1000.**p[12], p[12])
        else:
            t = jnp.full_like(pressure, p[1])
        vmr = 10.**p[3:3+len(opas),None] * factors
        mu, h2, he = composition(vmr, mass) if bulk is None else bulk
        gravity = art.gravity_profile(t, mu, radius, g0)[:,0]
        # The geometric limit gives a grey aerosol. Only its amplitude is fitted.
        mmr = 10.**p[2] * (pressure/(pressure+.001))**p[13]
        cloud = layer_optical_depth_cloudgeo(art.dParr, 3., mmr, 1.e-3, 1.5, gravity)
        tau = cloud[:,None] * powerlaw_clouds(jnp.asarray(nu), 1., 2500., p[14])
        for gas, ray, cont in zip((h2, he), scattering, cia_ops):
            logac = cont.logacia_matrix(t) if gradient else cont.logacia_vector(p[1])[None,:]
            tau = tau + art.opacity_profile_cia(logac, t, h2, gas, mu, gravity)
            tau = tau + art.opacity_profile_xs(ray, gas, mu, gravity)
        for i, opa in enumerate(opas):
            xs = opa.xsmatrix(t) if cross_sections is None else cross_sections[i]
            tau = tau + art.opacity_profile_xs(xs, vmr[i], mu, gravity)
        for xs, trace in extra:
            tau = tau + art.opacity_profile_xs(xs, trace, mu, gravity)
        return p[0]*art.run(tau, t, mu, radius, g0)

    return transit


def load(names=GASES, prefix="a", optics="responseA", gradient=False):
    if jax.default_backend() != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("Require CUDA in double precision.")
    with np.load(ROOT/optics/"detector.npz") as det:
        nu = det["nu"]
        start, weights = jnp.asarray(det["start"]), jnp.asarray(det["weights"])
    def restore(name):
        now = time.monotonic()
        name = "CO2def" if name == "CO2" else name
        table = OpaDiffgrid.from_saved_opa(str(ROOT / (prefix+name) / "opa.npz"))
        np.testing.assert_array_equal(nu, table.nu_grid)
        print("Loaded", name, table.molmass, round(time.monotonic()-now,2), flush=True)
        return table

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        grid = list(pool.map(restore, names))
    art = geometry(nu, len(grid[0].pressure_grid))
    for table in grid:
        table.check_pressure_grid(art.pressure)
    high = atmosphere(art, grid, gradient=gradient)

    def predict(p, factors, bulk=None):
        return sample(start, weights, high(p, factors, bulk=bulk))

    return art, grid, high, predict
