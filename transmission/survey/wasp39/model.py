"""One isothermal atmosphere and two evaluation paths on exactly the same grid."""
import json

import jax
import jax.numpy as jnp
import numpy as np

from exojax.rt import ArtTransPure
from exojax.rt.chord import chord_geometric_matrix, chord_geometric_matrix_lower
from exojax.rt.rtransfer import rtrun_trans_pureabs_simpson
from exojax.utils.astrofunc import gravity_jupiter
from exojax.utils.constants import RJ, Rs, kB, opacity_factor
from measure import BASE, GASES, radius
from run import digest, WORK

NAMES = ("D1", "T", "log_cloud", "slope", *GASES)
LOW = np.array([12000., 600., -32., 0., -7., -10., -8., -11., -10., -9.])
HIGH = np.array([22000., 1350., -24., 6., -1.3, -1.7, -1., -3., -3.5, -3.])
START = np.array([18500., 900., -27., 1., -2.5, -4., -3., -8., -5., -5.])
MODELS = ("all", *GASES[:5])


def transform(u, omit):
    free = np.array(NAMES) != omit
    p = np.full((*u.shape[:-1], len(NAMES)), -np.inf)
    p[..., free] = LOW[free] + (HIGH[free]-LOW[free])*u
    return p


def thin(start, weight, step):
    """Subsample incident frequencies for a proposal, retaining every pixel."""
    if step == 1:
        return start, weight
    w = np.pad(weight, ((0,0), (0,step)))
    indices = (-start % step)[:, None] + np.arange(0, weight.shape[1], step)
    w = np.take_along_axis(w, indices, axis=1)
    return (start + step-1)//step, w/w.sum(1, keepdims=True)


def load_band(b, optics, step=1, verify=False, temperature_slice=slice(None)):
    assert jax.default_backend() == "gpu" and jax.config.x64_enabled
    info = json.loads((WORK/optics/"response.json").read_text())[b]
    root = WORK/info["job"]
    grid = json.loads((root/"grid.json").read_text())
    path = WORK/optics/f"{b}.npz"
    if verify:
        assert digest(path) == info["file"]
    temps = grid["temps"][temperature_slice]
    assert np.allclose(temps, np.linspace(temps[0], temps[-1], len(temps)))
    with np.load(path) as f:
        nu = f["nu"][::step]
        start, weight = thin(f["start"], f["weight"], step)
        ray = f["ray"][::step]
        cia = f["cia"][temperature_slice, ::step]
    art = ArtTransPure.from_pressure_boundaries(1.e-10, 1., grid["layers"], nu_grid=nu)
    art.change_temperature_range(500., 1500.)
    np.testing.assert_allclose(art.pressure, grid["pressure"], rtol=1.e-12)
    assert len(nu) >= start.max()+weight.shape[1]
    mass = jnp.asarray(grid["masses"])
    pressure = jnp.asarray(art.pressure)

    def stack(gas):
        x = np.empty((len(temps), len(pressure), len(nu)), np.float32)
        for i, t in enumerate(temps):
            path = root/f"{gas}-{t}.npy"
            if verify:
                assert digest(path) == grid["files"][path.name]
            x[i] = np.load(path, mmap_mode="r")[:, ::step]
        return jnp.asarray(x)

    inputs = (tuple(stack(gas) for gas in GASES), *map(jnp.asarray, (nu, ray, cia, start, weight)))

    def high(p, args, reference=False):
        dtype = jnp.float64 if reference else jnp.float32
        lines, freq, scattering, collision, _, _ = args
        d, t, log_cloud, slope = p[:4]
        vmr = 10.**p[4:]
        bulk = 1. - vmr.sum()
        mu = jnp.full_like(pressure, bulk*(.8547*2.01588 + .1453*4.0026) + mass @ vmr)
        r = jnp.sqrt(d*1.e-6) * .939*Rs
        g = gravity_jupiter(r/RJ, .281)
        profile = jnp.full_like(pressure, t)
        grav = art.gravity_profile(profile, mu, r, g)[:, 0]
        idx = (t-temps[0])/(temps[1]-temps[0])
        i = jnp.clip(jnp.floor(idx).astype(int), 0, len(temps)-2)
        f = idx-i
        cont = bulk*scattering + 10.**log_cloud*(freq/2500.)**slope
        coef = (1.-f)*collision[i] + f*collision[i+1]
        ratios = vmr.astype(dtype)
        frac = f.astype(dtype)
        xs = sum((x[i]*((1-frac)*v) + x[i+1]*(frac*v)) for x,v in zip(lines, ratios))
        if reference:
            tau = art.opacity_profile_xs(xs+cont, 1., mu, grav)
            tau += art.opacity_profile_cia(jnp.log10(coef)[None, :], profile, bulk, bulk, mu, grav)
            return d*art.run(tau, profile, mu, r, g)
        # CIA per molecule is proportional to number density. Scale before casting.
        ci = (coef*(1.e6*bulk**2/(kB*t))).astype(dtype)
        column = opacity_factor*jnp.asarray(art.dParr)/(mu*grav)
        tau = (xs+cont.astype(dtype)+pressure.astype(dtype)[:, None]*ci)*column.astype(dtype)[:, None]
        h, lower = art.atmosphere_height(profile, mu, r, g)
        chord = jnp.vstack((chord_geometric_matrix(h, lower), chord_geometric_matrix_lower(h, lower)))
        mid, edge = jnp.split(chord.astype(dtype) @ tau, 2)
        return d*rtrun_trans_pureabs_simpson(mid, edge, lower.astype(dtype), h.astype(dtype))

    def predict(p, args, reference=False):
        start, w = args[-2:]
        depth = high(p, args, reference)
        ix = start[:, None] + jnp.arange(w.shape[1])
        y = jnp.sum(depth[ix]*w, axis=1)
        return y-BASE if b == "M" else radius(jnp.sqrt(y*1.e-6))
    return predict, high, inputs


def load(bands="GSM", steps=(1,1,1), optics=("optG1","optS1","optM1"), **kwargs):
    pieces = [load_band(*args, **kwargs) for args in zip(bands, optics, steps, strict=True)]
    def forward(p, data):
        return tuple(part[0](p, x) for part,x in zip(pieces, data))
    return forward, tuple(part[2] for part in pieces)
