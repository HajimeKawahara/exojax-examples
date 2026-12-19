"""Test whether the stalled P7 affine correction can stay in the temperature table.

Interface two must be radiative or convective. In each case only its own
active equality and the top equality are needed in addition to the universal
flux and stability inequalities. The remaining 31 interfaces may take either
state. Linear programming proposes multipliers. The proof uses rationals.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from check_rce_p7_grid_refresh_2026_12_15 import ORIGINAL, PROOF, grid, job, pin, read, require, ROOT
import check_rce_p7_grid_refresh_2026_12_15 as retry


def bounds(x, q, j, active):
    """Return rows for J dx + q <= eps. Append two lower inequalities."""
    require(x.shape == (33,) and j.shape == (65, 33) and q.shape == (65,)
            and all(np.isfinite(a).all() for a in (x, q, j)), "Invalid frozen problem")
    lower = [0, 34 if active else 2]
    tolerance = np.r_[np.full(33, .1), np.full(32, 1.e-8)]
    return np.vstack((j, -j[lower])), np.r_[q, -q[lower]], np.r_[tolerance, tolerance[lower]]


def certificate(x, q, j, active, weights):
    a, b, e = bounds(x, q, j, active)
    w = list(map(Fraction, weights))
    require(len(w) == 67 and min(w) >= 0 and sum(w) > 0, "Invalid multiplier")
    # Form the sum before minimizing. Each independent coordinate ranges over
    # a slightly wider interval than the original log temperature bounds.
    lo, hi = Fraction("7.31"), Fraction("8.42")
    require(float(lo) < np.log(1500.) < np.log(4500.) < float(hi), "Invalid box")
    total = sum(v*(Fraction(float(t))-Fraction(float(s))) for v, t, s in zip(w, b, e))
    for xk, column in zip(x, a.T, strict=True):
        g = sum(v*Fraction(float(t)) for v, t in zip(w, column) if v)
        total += g*((lo if g >= 0 else hi)-Fraction(float(xk)))
    require(total > 0, "No strict separation")
    return dict(active=active, weights=weights, minimum=str(total), decimal=float(total))


def prove(x, q, j, active):
    a, b, e = bounds(x, q, j, active)
    scales = np.max(abs(a), axis=1)
    require(min(scales) > 0, "Zero row")
    # Minimize the largest scaled left side. Only a dual candidate is needed.
    fit = linprog(np.r_[np.zeros(33), 1.], np.column_stack((a/scales[:, None], -np.ones(67))),
                  (e-b)/scales, bounds=[*zip(7.31-x, 8.42-x), (None, None)], method="highs")
    require(fit.success, "No candidate")
    w = np.maximum(0., -fit.ineqlin.marginals)/scales
    return certificate(x, q, j, active, [format(v, ".8g") for v in w])


def diagnose(row):
    require((row["event"], row["group"], row["index"], row["error"]) ==
            ("failed", "rays", 1, "Cycling linearized active set"), "Different failure")
    start, first, stop = row["attempts"]
    require(start["derivative"] and not first["derivative"] and not stop["derivative"]
            and first["x"] == start["x"], "Different refresh sequence")
    x, q = np.array(stop["x"]), np.array(stop["q"])
    j = np.array(start["matrix"])[:, :33]
    _, initial = job.branch.active_step(np.array(start["q"]), j, np.zeros(32, bool))
    dx, mask = job.branch.active_step(np.array(first["q"]), j, initial)
    require(np.array_equal(np.array(first["x"])+dx, x)
            and np.all((np.log(1500.) <= x) & (x <= np.log(4500.))), "Different first correction")
    try:
        job.branch.active_step(q, j, mask)
    except ValueError as exc:
        require(str(exc) == row["error"], "Different affine stop")
    else:
        raise ValueError("Missing cycle")
    return dict(parameters=row["parameters"], initial_active_interfaces=(np.flatnonzero(mask)+1).tolist(),
                initial_error_K=float(max(abs(np.exp(first["x"])*dx))),
                maximum_log_step=float(max(abs(dx))), tested_interface=2,
                log_temperature_box=[7.31, 8.42], certificates=[prove(x, q, j, k) for k in (False, True)])


def analyze():
    data = grid.review(ORIGINAL, False)
    require(data == read(PROOF), "Unverified grid")
    hit, = [row for row in grid.audit.audit.continuation.read_rows(ORIGINAL)
            if row.get("group") == "rays" and row["index"] == 1]
    archive = data["archive"].copy()
    for source in (PROOF, ORIGINAL, __file__, retry.__file__, job.branch.__file__):
        key, value = str(Path(source).resolve().relative_to(ROOT)), pin(source)["sha256"]
        require(archive.setdefault(key, value) == value, "Changed source")
    return dict(schema="exojax.p7-cycle/1", archive=archive, **diagnose(hit),
                scope="The saved linearization at the stalled step. No claim about nonlinear existence.",
                flux_tolerance_cgs=.1, stability_tolerance=1.e-8, nonlinear_loss_established=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = analyze()
    with args.output.open("x") as out:
        print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), file=out)
    print([t["decimal"] for t in result["certificates"]])
