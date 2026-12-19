"""Local branch diagnostics for the fixed WASP-18b opacity model.

These are first-order diagnostics, not a prior-wide smoothness certificate.
Structural RORR ties with identical directional slopes are distinguished from
ties that can split to first order. No optical-depth floor or tie smoothing is
introduced into the forward model.
"""

import jax
import jax.numpy as jnp
import numpy as np

from exojax.opacity.ckd.mixing import _mix_two
from exojax.utils.constants import bar_cgs, m_u


def species_depths(column, log_temperature, parameters):
    """Return precisely the abundance-weighted inputs to the column's RORR."""
    temperature = jnp.exp(log_temperature)
    chemistry = column.chemistry(temperature, parameters[0], parameters[1])
    amount = jnp.diff(column.boundaries) * bar_cgs / (
        column.settings.gravity_cgs * m_u * chemistry.mmw[:-1])
    return jnp.stack([
        opa.xstensor_ckd(temperature[:-1], column.pressure)
        * (amount * chemistry.x[:-1, column.chemistry.species.index(name)]
           * column.isotope_fractions[name])[:, None, None]
        for name, opa in column.ckd.items()
    ])


def rorr_directional_margins(depths, tangent, weights):
    """Follow each actual RORR merge and bound its linearized sorting margin.

    The minimum crossing step is in units of the supplied tangent direction.
    It is a linear estimate, not a guaranteed finite neighborhood. Near ties
    are defined relative to each layer/band's optical-depth scale (64 ulps).
    Equal values with unequal slopes do not certify a smooth derivative.
    """
    weights = weights / jnp.sum(weights)
    species, slopes = (jnp.moveaxis(value, 2, -1) for value in (depths, tangent))
    mix = jax.vmap(jax.vmap(_mix_two, in_axes=(0, 0, None)), in_axes=(0, 0, None))
    eps = 64 * jnp.finfo(depths.dtype).eps

    def add(carry, pair):
        a, da = carry
        b, db = pair
        shape = a.shape[:-1] + (a.shape[-1] ** 2,)
        values = (a[..., :, None] + b[..., None, :]).reshape(shape)
        derivatives = (da[..., :, None] + db[..., None, :]).reshape(shape)
        order = jnp.argsort(values, axis=-1, stable=True)
        gap = jnp.diff(jnp.take_along_axis(values, order, axis=-1), axis=-1)
        slope_gap = jnp.abs(jnp.diff(jnp.take_along_axis(derivatives, order, axis=-1), axis=-1))
        scale = jnp.max(jnp.abs(values), axis=-1, keepdims=True)
        slope_scale = jnp.max(jnp.abs(derivatives), axis=-1, keepdims=True)
        near = gap <= eps * scale
        splitting = near & (slope_gap > eps * slope_scale)
        crossing = jnp.where(slope_gap > 0, gap / jnp.where(slope_gap > 0, slope_gap, 1), jnp.inf)
        mixed, derivative = jax.jvp(lambda x, y: mix(x, y, weights), (a, b), (da, db))
        return (mixed, derivative), (jnp.sum(near), jnp.sum(splitting), jnp.min(crossing))

    _, (ties, splitting, crossing) = jax.lax.scan(
        add, (species[0], slopes[0]), (species[1:], slopes[1:]))
    return dict(near_ties=jnp.sum(ties), splitting_near_ties=jnp.sum(splitting),
                minimum_linear_crossing_step=jnp.min(crossing))


def temperature_margins(column, temperature):
    """Report distances to domain boundaries and piecewise-linear table knots."""
    temperature = np.asarray(temperature)
    lo, hi = column.temperature_range
    grids = {"ckd:" + name: np.asarray(opa.ckd_info.T_grid)
             for name, opa in column.ckd.items()}
    grids.update({"cia:" + "/".join(pair): np.asarray(table.tcia)
                  for pair, table in column.cia.items()})
    return dict(domain_K=float(min(np.min(temperature - lo), np.min(hi - temperature))),
                table_knots_K={name: float(np.min(np.abs(temperature[:-1, None] - grid)))
                               for name, grid in grids.items()},
                diffgrid="Interior Hermite knots are C1; clipping requires a separate audit.")
