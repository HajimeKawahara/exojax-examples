"""Preserve distance to the C/O boundary in an independent trajectory audit.

A finite logit can map to exactly 0.2 after adding the lower bound.
The offset sigmoid(z) stays positive. Translating the unit-width C/O
interval changes neither the physical Jacobian nor the prior in logits.
Only the audit uses translated keys. Physical requests stay unchanged.
"""

import jax
import numpy as np
from scipy.special import expit

from nuts import box


def offset_view(plan, run, bank, logits):
    """Relabel each recorded measurement using the logit from that exact evaluation."""
    lo, hi = (np.array(plan[k], float) for k in ("lower", "upper"))
    if (lo[1], hi[1]) != (.2, 1.2):
        raise ValueError("Expected the P7 C/O interval")
    points = np.asarray(run["visited"])
    z = np.asarray(logits)
    if z.shape != points.shape or not np.isfinite(z).all() or not np.array_equal(box(z, lo, hi)[0], points):
        raise ValueError("Logits do not reproduce the physical requests")

    moved = points.copy()
    u = np.asarray(jax.nn.sigmoid(z[:, 1]))
    if (not np.all((0. < u) & (u < 1.)) or not np.array_equal(lo[1]+u, points[:, 1])
            or not np.allclose(u, expit(z[:, 1]), atol=0., rtol=1.e-14)
            or not np.allclose(np.log(u)-np.log1p(-u), z[:, 1], atol=1.e-12, rtol=0.)):
        raise ValueError("Lost C/O offset precision")
    moved[:, 1] = u
    lookup = {tuple(p): q.tolist() for p, q in zip(points, moved, strict=True)}
    pairs = {tuple(q): bank[p] for p, q in lookup.items()}
    if len(pairs) != len(points) or len(lookup) != len(points):
        raise ValueError("Ambiguous physical coordinates")

    events = [dict(e, theta=lookup[tuple(e["theta"])]) if "theta" in e else e for e in run["events"]]
    starts = np.array(plan["starts"], float)
    starts[:, 1] -= lo[1]
    lo[1], hi[1] = 0., 1.
    settings = dict(plan, lower=lo.tolist(), upper=hi.tolist(), starts=starts.tolist())
    return settings, dict(run, visited=moved.tolist(), events=events), pairs
