"""Linear thermal response of a certified P7 state at fixed composition."""

import numpy as np

import _rce_wasp18b_p8_convective_stability as stability
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, require


FILES = (__file__, stability.__file__, ROOT / "examples/_rce_wasp18b.py")


def rates(row, setup):
    """Check both mode damping and the instantaneous capacity-weighted norm."""
    t = np.asarray(row["temperature"])
    j = np.asarray(row["jacobian"])
    mask = np.asarray(row["native"]["convective_mask"])
    column = setup["configuration"]["column"]
    require(t.shape == (33,) and j.shape == (65, 36) and not mask[-1]
            and row["native"]["iterations"] == row["native"]["status"] == 0, "Uncertified P7 state")
    red = stability.reduce_energy(j[:, :33], np.log(t), setup["domains"]["chemistry_pressure_bar"],
        column["pressure_boundaries_bar"], column["settings"]["gravity_cgs"], 1.e4, mask)
    a = red.operator
    w = np.sqrt(red.group_capacity)
    scaled = a*w[:, None]/w
    eigen = np.linalg.eigvals(a)
    mu = np.linalg.eigvalsh((scaled+scaled.T)/2)[-1]
    require(np.isfinite(eigen).all() and np.isfinite(mu) and eigen.real.max() <= mu + 1.e-14, "Invalid rates")
    return dict(modes=len(a), unstable=int(np.sum(eigen.real >= 0)), slowest_per_s=float(max(eigen.real)),
                maximum_norm_rate_per_s=float(mu), **red.checks)


def summarize(rows):
    return dict(states=len(rows), modes=sum(r["modes"] for r in rows), unstable=sum(r["unstable"] for r in rows),
                slowest_per_s=max(r["slowest_per_s"] for r in rows),
                maximum_norm_rate_per_s=max(r["maximum_norm_rate_per_s"] for r in rows),
                scope="Linearized energy at each measured state with instantaneous isentropic adjustment.")
