"""Integrate PHOENIX-weighted depths through the ExoJAX NIRSpec response."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csr_matrix

from exojax.postproc.response import ipgauss_variable_sampling
from instrument import star, table, sigma

C = 299792.458


def velocities(count=9):
    # Use the existing fixed-radius design, keeping measured depths out.
    with np.load("work/noise2/scores.npz") as cal:
        t = cal["time"].mean(0)
        phase = (t - cal["t0"]) * (2 * np.pi / 5.7214742)
        depth = 1. - cal["fit"][:, 1].mean(0)
    keep = (np.arange(t.size) >= 3) & ((np.arange(t.size) < 784) | (np.arange(t.size) >= 880))
    x = np.c_[np.ones_like(t), t - t.mean()]
    weight = keep * depth * (depth - x @ np.linalg.lstsq(x[keep], depth[keep], rcond=None)[0])
    v = (2 * np.pi * 18.0923 * .67 * 695700 / (5.7214742 * 86400)) * np.sin(phase)
    edges = np.linspace(-7.5, 7.5, count+1)
    mass = np.histogram(v, edges, weights=weight)[0]
    speed = np.histogram(v, edges, weights=weight*v)[0]
    good = mass > 1.e-10
    return speed[good]/mass[good], mass[good]/mass[good].sum()


def calibration(g, wave, variant):
    data = json.loads(Path("work/response2/response.json").read_text())
    shift, factor = np.zeros((2, len(wave)))
    for j in (0, 1):
        rows = data[f"NRS{j+1}"]
        quarter = np.array([rows[f"quarter_{k}"]["parameters"] for k in range(4)])
        x = [np.mean(w) for w in np.array_split(g["wave"][g["d"]==j], 4)]
        mask = (wave > 3.77) == j
        shift[mask] = np.polyval(np.polyfit(x, quarter[:,0], 1), wave[mask])
        factor[mask] = rows["full"]["parameters"][1]
        if variant == "quarter":
            shift[mask] = np.interp(wave[mask], x, quarter[:,0])
            factor[mask] = np.interp(wave[mask], x, quarter[:,1])
        if variant in ("full", "outside"):
            shift[mask], factor[mask] = rows[variant]["parameters"][:2]
    if variant in ("plus", "minus"):
        shift += .12 if variant == "plus" else -.12
    if variant in ("wide", "narrow"):
        factor *= 1.12 if variant == "wide" else .88
    return shift, factor


@jax.jit
def response_weights(nu, targets, beta, velocities, time_weights, photons, pixel_weights):
    # The instrument is linear. Cache its derivative once per fixed response.
    def integrate(flux, grid, output_nu, std, v):
        broadened = ipgauss_variable_sampling(output_nu, grid, flux, std, v)
        return pixel_weights @ broadened

    derivative = jax.grad(integrate)
    def one(v, photon):
        kernel = jax.vmap(derivative, in_axes=(0,0,0,0,None))(
            photon, nu, targets, jnp.broadcast_to(beta[:,None], targets.shape), v)
        return photon * kernel

    weights = jax.lax.map(lambda row: one(*row), (velocities, photons))
    weights = jnp.einsum("i,ijk->jk", time_weights, weights)
    return weights / weights.sum(axis=1, keepdims=True)


def response(nu, g, variant="base", public=None, order=5):
    if public is None:
        wave, interval = g["wave"], g["hi"] - g["lo"]
        pix = interval
    else:
        wave, interval = public
        pix = wave / (2.2 * table(wave))
    shift, scale = calibration(g, wave, variant)
    center = wave - pix * shift
    blur = sigma(wave, pix, scale * wave / table(wave))
    beta = C * blur / wave
    speed, time_weights = velocities()
    if variant == "static":
        speed, time_weights = np.array([0.]), np.array([1.])
    if variant in ("red", "blue"):
        speed += 10. if variant == "red" else -10.
    lam, flux = star(dict(cool=4000, hot=4500).get(variant, 4400))
    nw = int(np.ceil(np.max((7*blur + interval/2) / wave + .00010) / np.log(nu[1]/nu[0])))
    start = np.searchsorted(nu, 1.e4 / center) - nw
    assert start.min() >= 0 and start.max() + 2*nw <= len(nu)
    nodes, weights = leggauss(order)
    out = 1.e4/(center[:,None]+interval[:,None]*nodes/2)
    idx = start[:,None].astype(np.int32) + np.arange(2*nw,dtype=np.int32)
    # On a log-wavelength grid the stellar photon count is proportional to F_nu.
    stellar = np.array([np.interp(1.e4/nu * np.exp(v/C), lam, flux) for v in speed])
    if variant == "smooth":
        stellar[:] = 1.
    k = np.empty(idx.shape)
    for left in range(0, len(idx), 192):
        rows = slice(left, left+192)
        ix = idx[rows]
        k[rows] = response_weights(nu[ix], out[rows], beta[rows], speed,
                                   time_weights, stellar[:,ix], weights)
    np.testing.assert_allclose(k.sum(1), 1., atol=2.e-12, rtol=0.)
    return start, k


def matrix(nu, g, **kwargs):
    start, k = response(nu, g, **kwargs)
    idx = start[:,None] + np.arange(k.shape[1])
    return csr_matrix((k.ravel(),idx.ravel(),np.arange(len(k)+1)*k.shape[1]),shape=(len(k),len(nu)))


def sample(start, weights, depths):
    indices = jnp.asarray(start, dtype=jnp.int32)[:,None] + jnp.arange(weights.shape[1], dtype=jnp.int32)
    return jnp.sum(jnp.asarray(weights) * depths[indices], axis=1)
