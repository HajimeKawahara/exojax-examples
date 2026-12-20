"""Split the P8 cell-source emission at fixed composition and temperature."""

from copy import copy

import jax
import jax.numpy as jnp

import _rce_wasp18b as model
from _rce_wasp18b_p8_cell_source import absorption_fluxes


def cell_emission(column, temperature, bottom, depth):
    """Return escaping thermal flux per cell and from the black lower boundary.

    The P8 source has three entries per cell and one for the bottom.
    Thermal transfer is linear in these sources at fixed optical depth.
    A separate multiplier for each cell and wavenumber therefore gives
    the exact flux decomposition in one reverse pass.
    """
    def emergent(scale):
        def source(t):
            factors = jnp.concatenate((jnp.repeat(scale[:-1], 3, axis=0), scale[-1:]))
            return model.piBarr(t, column.nu) * factors

        flux = absorption_fluxes(
            depth, temperature, bottom, column.pressure, column.boundaries,
            source, column.mus, column.angular_weights,
        ).upward[0]
        return flux.sum(), flux

    shape = (depth.shape[0] + 1, depth.shape[1])
    return jax.grad(emergent, has_aux=True)(jnp.ones(shape, dtype=depth.dtype))


def opacity_components(column, temperature, gas, tables):
    """Use the column's own optical depths for lines, H-minus and each CIA pair."""
    part = copy(column)
    # Only the H-minus continuum uses the electron density directly.
    # Keep the equilibrium abundances and mean molecular mass fixed.
    no_electrons = gas._replace(number_density_e=jnp.zeros_like(gas.number_density_e))

    def depth(state):
        return part.optical_depth(temperature, state, resolved=True, resolved_tables=tables)

    part.cia = {}
    for name, opacity in column.lbl.items():
        part.lbl = {name: opacity}
        yield depth(no_electrons)
    part.lbl = {}
    yield depth(gas)
    for pair, table in column.cia.items():
        part.cia = {pair: table}
        yield depth(no_electrons)


def emission_budget(column, temperature, bottom, parameters, gas, tables):
    """Split a resolved P8 chunk at the fitted temperature and composition.

    Return total and reflected flux, thermal flux by cell (bottom last),
    thermal flux by absorber (line tables, H-minus, then CIA pairs in input
    order), and the summed and original depths for a consistency check.
    """
    if model.absorption_fluxes is not absorption_fluxes:
        raise ValueError("Prepare the P8 cell-source column before splitting its flux.")
    depth = column.optical_depth(temperature, gas, resolved=True, resolved_tables=tables)
    cells, thermal = cell_emission(column, temperature, bottom, depth)
    # LTE absorbers share the local Planck source. Split before binning.
    per_depth = cells[:-1] / jnp.where(depth > 0, depth, 1.0)
    parts = []
    total_depth = jnp.zeros_like(depth)
    for part in opacity_components(column, temperature, gas, tables):
        parts.append(jnp.sum(per_depth * part, axis=0))
        total_depth = total_depth + part

    total = column.fluxes(temperature, bottom, parameters, gas, resolved=True,
                          resolved_tables=tables).upward[0]
    reflected = total - thermal
    return total, reflected, cells, jnp.stack(parts), total_depth, depth
