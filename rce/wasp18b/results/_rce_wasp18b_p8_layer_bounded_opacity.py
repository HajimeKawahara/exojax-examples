"""Evaluate independent layer opacity in bounded blocks using native formulas."""

from contextlib import contextmanager
from copy import copy

import jax
import jax.numpy as jnp

from diagnose_rce_wasp18b_p8_initialization import pin


def blocked(original, column, temperature, chemistry, *, layer_batch=128):
    n = temperature.size
    if temperature.ndim != 1 or column.pressure.shape != (n,) or column.boundaries.shape != (n+1,):
        raise ValueError('Require aligned physical layer coordinates')
    fields = ('x', 'mmw', 'number_density_e', 'number_density_h')
    if any(getattr(chemistry, key).shape[0] != n+1 for key in fields):
        raise ValueError('Require chemistry at every layer and the bottom node')

    def piece(start, size):
        local = copy(column)
        local.pressure = jax.lax.dynamic_slice_in_dim(column.pressure, start, size)
        local.boundaries = jax.lax.dynamic_slice_in_dim(column.boundaries, start, size+1)
        state = chemistry._replace(**{key: jax.lax.dynamic_slice_in_dim(
            getattr(chemistry, key), start, size+1) for key in fields})
        values = jax.lax.dynamic_slice_in_dim(temperature, start, size)
        return original(local, values, state)

    count, remainder = divmod(n, layer_batch)
    if not count:
        return original(column, temperature, chemistry)
    values = jax.lax.map(lambda start: piece(start, layer_batch), jnp.arange(count)*layer_batch)
    values = values.reshape((-1, *values.shape[2:]))
    if remainder:
        values = jnp.concatenate((values, piece(count*layer_batch, remainder)), axis=0)
    return values


@contextmanager
def layer_bounded_opacity(report, *, layer_batch=128):
    import _rce_wasp18b as column
    original = column.Wasp18bColumn.optical_depth
    if not isinstance(layer_batch, int) or layer_batch < 1:
        raise ValueError('Use a positive layer batch')
    record = dict(driver=pin(__file__), column_driver=pin(column.__file__), layer_batch=layer_batch,
        restored=False, scope='Same original opacity formula per layer; complete chemistry, grid and radiation retained')
    report['layer_bounded_opacity_adapter'] = record

    def optical_depth(self, temperature, chemistry, *, resolved=False, resolved_tables=None):
        if resolved or resolved_tables is not None or temperature.size <= layer_batch:
            return original(self, temperature, chemistry, resolved=resolved, resolved_tables=resolved_tables)
        return blocked(original, self, temperature, chemistry, layer_batch=layer_batch)

    column.Wasp18bColumn.optical_depth = optical_depth
    try:
        yield
    finally:
        column.Wasp18bColumn.optical_depth = original
        record['restored'] = column.Wasp18bColumn.optical_depth is original
