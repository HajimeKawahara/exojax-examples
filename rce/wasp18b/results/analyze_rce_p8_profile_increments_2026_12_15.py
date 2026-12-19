"""Compare pressure increments on one fixed log pressure interval.

Use the union of all centers and the bottom. For linear interpolation in
log pressure the supremum is attained at a knot. Integrate the squared
difference exactly on each interval and check it by two-point quadrature.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_pressure_2026_12_15 as pressure
from analyze_rce_p8_pressure_2026_12_15 import ROOT, pin, read, require, trial, verify


def increments(profiles):
    require(len(profiles) in (2, 3), "Expected two or three profiles")
    domain = profiles[0][0][[0, -1]]
    for p, u in profiles:
        require(p.ndim == 1 and p.size > 1 and u.shape == (p.size, 4)
                and np.isfinite(p).all() and np.isfinite(u).all()
                and np.array_equal(p[[0, -1]], domain) and p[0] > 0.
                and np.all(np.diff(p) > 0.) and np.all(u[:, 0] > 0.), "Different pressure support")
    knots = np.unique(np.concatenate([p for p, u in profiles]))
    x = np.log(knots)
    h = np.diff(x)[:, None]/(x[-1]-x[0])
    values = [np.column_stack([np.interp(x, np.log(p), v) for v in u.T]) for p, u in profiles]
    changes = np.diff(values, axis=0)
    left, right = changes[:, :-1], changes[:, 1:]
    square = np.sum(h*(left**2+left*right+right**2)/3., axis=1)
    g = (right-left)/np.sqrt(12.)
    center = (right+left)/2.
    independent = np.sum(h*((center-g)**2+(center+g)**2)/2., axis=1)
    require(np.allclose(square, independent, rtol=1.e-12, atol=0.), "Inconsistent quadrature")
    rms = np.sqrt(square)
    peak = np.max(abs(changes), axis=1)
    pressures = knots[np.argmax(abs(changes), axis=1)]
    return dict(layers=[p.size-1 for p, _ in profiles], knots=knots.size,
                interval_bar=domain.tolist(), rms=rms.tolist(), maximum=peak.tolist(),
                pressure_at_maximum_bar=pressures.tolist(),
                smaller_rms=(rms[1:] < rms[:-1]).tolist(),
                smaller_maximum=(peak[1:] < peak[:-1]).tolist())


def analyze(levels, corrected):
    require(levels == list(trial.LAYERS[:len(levels)]), "Unexpected refinement order")
    archive, early, late = {}, [], []

    def register(item):
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting input")

    for n in levels:
        if corrected:
            a, (t, dt, _, _), report, sources = pressure.evaluate(n)
            require(report["after_equilibration"]["derivative_verified"], "Unverified response")
        else:
            a, sources = trial.anchor(n), {}
        for item in a.descriptor.values():
            register(item)
        proof = read(verify(a.descriptor["audit"]))
        for inputs in (sources, proof["archive"]):
            for k, v in inputs.items():
                register(dict(path=str(ROOT/k), sha256=v))
        key = (a.p.tolist(), a.saved["model_fingerprint"]["sha256"])
        if early:
            require(key == reference, "Mismatch in model inputs")
        reference = key
        p = np.asarray(a.saved["pressure_nodes_bar"])
        early.append((p, np.column_stack((a.t, a.dt7))))
        if corrected:
            late.append((p, np.column_stack((t, dt))))
    for path in (__file__, pressure.__file__, trial.__file__):
        register(pin(path))
    return dict(schema="exojax.rce-profile-increments/1", archive=archive,
                parameters=key[0], corrected_fingerprint=key[1],
                columns=["temperature_K", "dT_dlog10_metal", "dT_dC_O", "dT_dlog_irradiation"],
                scope="Log pressure interpolation at one candidate. The unmeasured top half layer is excluded.",
                p7=increments(early), p8=increments(late) if corrected else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layers", type=int, nargs="+")
    parser.add_argument("--corrected", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.layers, args.corrected)
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=out)
    print(result["p7"], result["p8"])
