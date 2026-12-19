"""Use the two contributing inverse-temperature nodes per pressure and ray.

Pressure interpolation remains linear in log pressure on log cross sections
and on their stored slopes. The evaluated atmosphere is held fixed here.
Only the high-resolution observation tables are subsampled.
"""

from copy import copy
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from _rce_wasp18b_streaming import pressure_interpolation, resample_pressure_values
from exojax.opacity.diffgrid import core


def retained(n, stride):
    """Subsample with the native endpoints, even on an even-length axis."""
    return np.r_[np.arange(0, n-1, stride), n-1]


def mapping(source, pressure, nt, p_stride, t_stride):
    ip = retained(len(source), p_stride)
    lo, hi, weights = pressure_interpolation(np.asarray(source)[ip], pressure)
    it = retained(nt, t_stride)
    return ip[lo], ip[hi], weights, np.pad(it, (0, nt-len(it)), mode="edge"), len(it)


def coefficients(t, table, spec):
    """Gather first, interpolating only the two bracketing table rows."""
    inv, lg, slope, floor = table
    lo, hi, weight, it, n = spec
    k = jnp.clip(jnp.searchsorted(inv[it], 1./t, side="right")-1, 0, n-2)
    index = it[k[:, None] + jnp.arange(2)]
    coords = inv[index]

    def selected(grid):
        left = grid[lo[:, None], index]
        return left + weight[:, None, None]*(grid[hi[:, None], index]-left)

    f, g = selected(lg), selected(slope)

    def at_node(u, values, x, y):
        log = core.interpolate_log_cross_section(u[None], values, x[None], y[None])[0]
        xs = core.cross_section_matrix(u[None], values, x[None], y[None], floor)[0]
        return xs, log

    evaluate = lambda temp: jax.vmap(at_node)(temp, coords, f, g)
    (xs, raw), (ds, change) = jax.jvp(evaluate, (t,), (jnp.ones_like(t),))
    ceiling = jnp.log(jnp.finfo(raw.dtype).max) - jnp.log(jnp.asarray(2., raw.dtype))
    eps = 64*jnp.finfo(raw.dtype).eps*jnp.maximum(1., abs(raw))
    close = jnp.minimum(abs(raw-floor), abs(raw-ceiling)) <= eps
    return xs, ds, close, change, eps


def reference(t, table, spec):
    """Independent full pressure remapping before native interpolation."""
    inverse, *grids, floor = table
    *p, it, n = spec
    arrays = [resample_pressure_values(g, p)[:, it[:n]] for g in grids]
    return jax.jvp(lambda u: core.cross_section_matrix(u, inverse[it[:n]], *arrays, floor),
                   (t,), (jnp.ones_like(t),))


class Matrix(NamedTuple):
    data: object

    def xsmatrix(self, t):
        if len(t) != len(self.data):
            raise ValueError("Changed layer alignment")
        return self.data


def profile(column, t, p, dt):
    """Differentiate chemistry once for all opacities, wavelengths and grids."""
    def fields(x):
        u, pars = x[:-3], x[-3:]
        gas = column.chemistry(u, pars[0], pars[1])
        return (u, pars, gas), gas.diagnostics

    x = jnp.asarray(np.r_[t, p])
    d = jnp.asarray(np.vstack((dt, np.eye(3))).T)
    z, push, checks = jax.linearize(jax.jit(fields), x, has_aux=True)
    if not (bool(column.temperature_valid(t[:-1], t[-1], p))
            and bool(jnp.all(checks.valid & checks.converged))):
        raise ValueError("Invalid reference state")
    return jax.block_until_ready((z, jax.lax.map(push, d)))


def transfer(column):
    @jax.jit
    def one(nu, star, tables, spec, value, directions):
        t = value[0][:-1]
        xs, dx = {}, {}
        near, split = jnp.int64(0), jnp.zeros(3, jnp.int64)
        for key in column.lbl:
            f, df, close, change, tol = coefficients(t, tables[key], spec)
            xs[key], dx[key] = f, df
            near += jnp.sum(close)
            def count(v):
                return jnp.sum(close & (abs(change*v[:-1, None]) > tol))
            split += jax.lax.map(count, directions[0])

        def flux(z, opacity):
            local = copy(column)
            local.nu, local.star_resolved = nu, star
            local.lbl = {key: Matrix(opacity[key]) for key in column.lbl}
            u, pars, gas = z
            return local.fluxes(u[:-1], u[-1], pars, gas, resolved=True).upward[0]

        result, push = jax.linearize(flux, value, xs)

        def action(v):
            return push(v, {k: m*v[0][:-1, None] for k, m in dx.items()})

        return jnp.vstack((result, jax.lax.map(action, directions))), near, split

    return one
