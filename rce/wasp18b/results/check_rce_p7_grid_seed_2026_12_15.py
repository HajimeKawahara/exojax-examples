"""Check the P7 nominal predictor and a continuous table of starting temperatures.

Keep every archived convergence failure. This experiment tests the first
guess only, before chemistry, radiation or posterior evaluation.
"""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

import check_rce_p7_current_2026_12_15 as current
import measure_rce_p7_bank_2026_12_15 as bank
import seed_grid
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

STUDY = ROOT/"mceg/studies/wasp18b"
RECOVERY = ROOT/"results/rce_p7_recovery_2026_12_15.jsonl"
DRAWS, SEED = 4096, 20270109


def design():
    original, anchors, files = bank.inputs()
    meta, settings, pinned = current.experiment()
    x, p, _ = zip(*map(bank.seed, anchors))
    grid = np.asarray(p)
    temperatures = np.array([r["state"]["temperature"]+[r["state"]["bottom_temperature"]] for r in anchors])
    limits = original["domains"]["temperature_K"]
    lo, hi = np.array(meta["prior_lower"]), np.array(meta["prior_upper"])
    initial = seed_grid.predictor(grid, temperatures, lo, hi, limits)
    with RECOVERY.open() as src:
        row = json.loads(src.readline())
    base = tuple(map(np.asarray, (row["x"], row["report"]["parameters"], row["q"], row["matrix"], row["mask"])))
    require(pin(RECOVERY) in pinned and np.array_equal(base[0], x[0])
            and np.array_equal(base[1], p[0]) and not base[-1].any() and limits == [1500., 4500.],
            "Changed nominal state")
    axes = tuple(map(np.unique, grid.T))
    midpoints = list(product(*[(a[1:]+a[:-1])/2 for a in axes]))
    require(grid.shape == (27, 3) and len(midpoints) == 8 and len(settings["starts"]) == 3,
            "Invalid test points")
    sources = [*files, *pinned, *map(pin, (__file__, seed_grid.__file__, bank.__file__, current.__file__))]
    return (initial, base, grid, axes, limits, np.asarray(x), sources, meta,
            dict(candidate=settings["starts"], cells=np.asarray(midpoints).tolist()))


def compare():
    initial, base, grid, axes, limits, states, files, meta, controls = design()
    archive = {}
    for item in files:
        path = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(path, item["sha256"]) == item["sha256"], "Changed input")

    def inspect(p):
        # Construct all 27 weights separately. Only eight can be nonzero.
        weights = np.ones(len(grid))
        for k, axis in enumerate(axes):
            a = axis[min(np.searchsorted(axis, p[k], side="right")-1, len(axis)-2)]
            b = axis[np.searchsorted(axis, a)+1]
            w = (p[k]-a)/(b-a)
            weights *= np.where(grid[:, k] == a, 1.-w, np.where(grid[:, k] == b, w, 0.))
        x = initial(p)
        discrepancy = float(np.max(abs(x-weights@states)))
        require(discrepancy < 1.e-13 and np.all(weights >= 0.) and abs(weights.sum()-1.) < 1.e-14
                and (weights > 0.).sum() <= 8 and np.array_equal(x, initial(p)), "Wrong interpolation")
        t = np.exp(x)
        require(t.min() >= limits[0] and t.max() <= limits[1], "Outside initial domain")
        try:
            old, mask = current.predict(base, p)
        except ValueError as exc:
            return dict(point=p.tolist(), error=str(exc), valid=False, difference=discrepancy,
                        initial_K=[t.min(), t.max()])
        y = np.exp(old)
        return dict(point=p.tolist(), prior_00_K=[y.min(), y.max()], initial_K=[t.min(), t.max()],
                    initial_convective=int(mask.sum()), difference=discrepancy,
                    valid=bool(y.min() >= limits[0] and y.max() <= limits[1]))

    anchors = [inspect(p) for p in grid]
    require(np.array_equal([initial(p) for p in grid], states), "Changed seed at grid nodes")
    checks = {k: [inspect(np.asarray(p)) for p in values] for k, values in controls.items()}
    random = [inspect(point) for point in np.random.default_rng(SEED).uniform(
        meta["prior_lower"], meta["prior_upper"], size=(DRAWS, 3))]
    failed = [r for r in random if not r["valid"]]
    return dict(schema="exojax.grid-start/1", archive=archive, thermal_bounds_K=limits,
                manifest=meta["manifest"], prior_lower=meta["prior_lower"], prior_upper=meta["prior_upper"],
                anchors=anchors, checks=checks, invalid_indices=[i for i, t in enumerate(anchors) if not t["valid"]],
                seed=SEED, draws=DRAWS, random_outside=sum("error" not in t for t in failed),
                random_failures=[t for t in failed if "error" in t],
                maximum_log_difference=max(t["difference"] for t in random+anchors+sum(checks.values(), [])),
                interpolated_domain_passed=True, interpolated_equilibria=0, prior_changed=False,
                scope="Prescribed initial log temperatures only. Every new point still requires a full nonlinear solve.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare()
    if args.output:
        with args.output.open("x") as f:
            print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=f)
    print(report["invalid_indices"], report["random_outside"], len(report["random_failures"]),
          report["maximum_log_difference"])
