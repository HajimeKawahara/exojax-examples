"""Keep only the two original Diffgrid knots used at each pressure.

A miss calls for a full read. The stored window never defines physical support.
"""

import jax
import jax.numpy as jnp
import numpy as np


def intervals(inverse, temperature):
    """Find the original adjacent knots for each layer of one profile."""
    grid, t = np.asarray(inverse), np.asarray(temperature)
    if (grid.ndim != 1 or len(grid) < 2 or t.ndim != 1 or not len(t)
            or not np.all(np.isfinite(grid) & (grid > 0.)) or np.any(np.diff(grid) <= 0.)
            or not np.all(np.isfinite(t) & (t > 0.))):
        raise ValueError("Invalid temperature coordinates")
    u = 1./t
    tol = 8.*np.finfo(np.float64).eps
    if np.any((u < grid[0]*(1.-tol)) | (u > grid[-1]*(1.+tol))):
        raise ValueError("Temperature outside the table")
    return np.clip(np.searchsorted(grid, u, side="right")-1, 0, len(grid)-2)


def covers(inverse, lower, profiles):
    """Exclude rounded knot hits. Every layer in the batch must match."""
    grid, k, t = map(np.asarray, (inverse, lower, profiles))
    if (grid.ndim != 1 or k.ndim != 1 or not k.size or not np.issubdtype(k.dtype, np.integer)
            or t.ndim != 2 or not len(t) or t.shape[1:] != k.shape
            or not np.all(np.isfinite(t) & (t > 0.)) or np.any((k < 0) | (k >= len(grid)-1))):
        return False
    left, right = grid[k], grid[k+1]
    guard = 64.*np.finfo(np.float64).eps*np.maximum(abs(left), abs(right))
    u = 1./t
    return bool(np.all((left+guard < u) & (u < right-guard)))


@jax.jit
def select(values, lower):
    """Gather adjacent knots without changing either endpoint or slope."""
    return values[jnp.arange(len(lower))[:, None], lower[:, None]+jnp.arange(2)]


@jax.jit
def expand(table, lower):
    """Present the original layer and temperature axes to the native interpolator.

    Only the requested pairs carry values. Any use of a missing knot gives a
    nonfinite result and fails the spectrum guard.
    """
    inverse, values, slopes, floor = table

    def restore(pair):
        if pair.ndim != 3 or pair.shape[:2] != (len(lower), 2):
            raise ValueError("Expected one pair per layer")
        cube = jnp.full((len(lower), len(inverse), pair.shape[2]), jnp.nan, pair.dtype)
        return cube.at[jnp.arange(len(lower))[:, None], lower[:, None]+jnp.arange(2)].set(pair)

    return inverse, restore(values), restore(slopes), floor
