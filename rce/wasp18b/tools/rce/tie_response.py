"""First-order sensitivity of a fixed active set to exact RORR ties.

The envelope treats rebinning as convex probability averages at fixed primal
depths. It covers permutations inside exactly equal groups in that model.
It excludes floating-point roundoff, finite-step crossings and other changes
of physical regime. It does not certify differentiability.
"""

import jax
import jax.numpy as jnp
import numpy as np

from exojax.opacity.ckd.mixing import _mix_two


def envelope(depth, slopes, weights):
    """Return stable depths, componentwise derivative radii and tie counts.

    Use one layer and band. The input slopes have shape (species, axis, g).
    Within an equal-depth group, total variation in stable sort order bounds
    the diameter of each slope component. Adding another nonnegative species
    preserves both absolute and depth-relative incoming error bounds.
    Convex averaging preserves each bound, even when a tie straddles a bin.
    """
    s, g = depth.shape
    if not s or not g or weights.shape != (g,) or slopes.ndim != 3 or slopes.shape[::2] != (s, g):
        raise ValueError("Expected aligned depths, slopes and weights")
    w = weights / jnp.sum(weights)

    def merge(state, inputs):
        a, da, absolute, relative, zero = state
        b, db = inputs
        v = (a[:, None] + b[None, :]).ravel()
        d = (da[:, :, None] + db[:, None, :]).reshape(da.shape[0], -1)
        order = jnp.argsort(v, stable=True)
        value = v[order][1:]
        tied = jnp.diff(v[order]) == 0
        gap = jnp.where(tied, abs(jnp.diff(d[:, order], axis=1)), 0.)
        absolute = absolute + gap.sum(axis=1)
        relative = relative + (gap / jnp.where(value > 0, value, 1.)).sum(axis=1)
        zero = zero | jnp.any((value == 0) & (gap > 0), axis=1)
        mixed, push = jax.linearize(lambda x, y: _mix_two(x, y, w), a, b)
        counts = jnp.stack((jnp.sum(tied), jnp.sum(jnp.any(gap > 0, axis=0))))
        return (mixed, jax.vmap(push)(da, db), absolute, relative, zero), counts

    zeros = jnp.zeros(slopes.shape[1], dtype=slopes.dtype)
    start = (depth[0], slopes[0], zeros, zeros, jnp.zeros_like(zeros, dtype=bool))
    (mix, _, absolute, relative, zero), counts = jax.lax.scan(merge, start, (depth[1:], slopes[1:]))
    relative_radius = relative[:, None]*mix
    radius = jnp.where(zero[:, None], absolute[:, None], jnp.minimum(absolute[:, None], relative_radius))
    valid = (jnp.all(jnp.isfinite(depth) & (depth >= 0)) & jnp.all(jnp.isfinite(slopes))
             & jnp.all(jnp.isfinite(w) & (weights > 0)) & jnp.all(jnp.isfinite(mix) & (mix >= 0)))
    return mix, jnp.where(valid, radius, jnp.nan), counts.sum(axis=0)


def implicit(matrix, forcing, response, error):
    """Propagate an absolute matrix envelope through A X + B = 0.

    error bounds [delta A, delta B]. If M = |inv(A)| E_A has infinity norm
    below one, (I - M)^{-1} is nonnegative and bounds repeated feedback.
    Include the observed residual of the nominal linear solver.
    """
    a, b, x, e = map(np.asarray, (matrix, forcing, response, error))
    n = len(a)
    if (a.shape != (n, n) or not n or b.ndim != 2 or b.shape[0] != n or not b.shape[1]
            or b.shape != x.shape or e.shape != (n, n+b.shape[1]) or np.any(e < 0.)
            or not all(np.isfinite(v).all() for v in (a, b, x, e))):
        raise ValueError("Invalid implicit sensitivity bounds")
    inverse = abs(np.linalg.solve(a, np.eye(n)))
    feedback = inverse @ e[:, :n]
    contraction = np.linalg.norm(feedback, ord=np.inf)
    if not contraction < 1.:
        raise ValueError("No contraction proof for the perturbed system")
    defect = abs(a@x+b) + e[:, :n]@abs(x) + e[:, n:]
    radius = np.linalg.solve(np.eye(n)-feedback, inverse@defect)
    if np.any(radius < 0) or not np.isfinite(radius).all():
        raise ValueError("Nonfinite or negative response radius")
    return float(contraction), defect, radius
