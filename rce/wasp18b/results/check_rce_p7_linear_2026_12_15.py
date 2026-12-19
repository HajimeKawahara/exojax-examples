"""Compare NUTS settings against the integrated linear response at the P7 start.

Use the original three logits, metric, seeds and observed errors. Vary the
duration of adaptation and tree limit separately. Every evaluation here is
analytic. No atmospheric solve, likelihood substitution or chain extension
is performed by this diagnostic.
"""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"mceg/studies/wasp18b/geometry.json"
DRAWS = 1000
CASES = list(product((1, 200), (2, 8)))
THRESHOLD = .22


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(path):
    import jax
    import numpyro
    import analyze_rce_p7_geometry_2026_12_15 as geometry
    import check_rce_p7_current_2026_12_15 as physical
    import linear_control
    import nuts
    from preflight_rce_wasp18b_p8_opacity_completion import pin, read, verify

    ref = read(SOURCE)
    r = ref["rows"][0]
    p, f, j, _ = geometry.trial.center(geometry.trial.inputs()[0])
    meta, settings, files = physical.experiment()
    lo, hi, y, s = map(np.asarray, (settings[k] for k in ("lower", "upper", "observed", "sigma")))
    require(not r["signs"] and meta["observation_sha256"] == ref["observations"]
            and np.array_equal(p, settings["starts"][0]) and settings["lower"] == ref["prior_lower"]
            and settings["upper"] == ref["prior_upper"], "Different local controls")
    probe = hi.copy()
    probe[1] = THRESHOLD
    mass, _, _ = geometry.bounded(np.array(r["linear_estimate"]), np.array(r["unconstrained_covariance"]),
                                  lo, probe, 96)
    density = linear_control.density(p, f, j, y, s)
    archive = dict(ref["archive"])
    for file in [*files, *map(pin, (__file__, SOURCE, linear_control.__file__, nuts.__file__))]:
        key = str(verify(file).relative_to(ROOT))
        require(archive.setdefault(key, file["sha256"]) == file["sha256"], "Conflicting physics")
    # Compare the local target to the independent physical-coordinate quadratic.
    for theta in np.array([r["box_mode"], r["box_mean"], *settings["starts"]]):
        value, derivative = jax.value_and_grad(lambda x:density(x)[0])(theta)
        u = (f+j@(theta-p)-y)/s
        np.testing.assert_allclose(value, -.5*u@u-np.log(s*np.sqrt(2*np.pi)).sum(), rtol=1.e-12)
        np.testing.assert_allclose(derivative, -j.T@(u/s), rtol=1.e-10, atol=1.e-10)
    with path.open("x") as stream:
        def save(**fields):
            print(json.dumps(fields, allow_nan=False), file=stream, flush=True)

        save(event="control", point=p.tolist(), spectrum=f.tolist(), jacobian=j.tolist(), settings=settings,
             source=pin(SOURCE), probability=mass/r["box_mass"], archive=archive,
             versions=dict(jax=jax.__version__, numpyro=numpyro.__version__, numpy=np.__version__))
        for warmup, depth in CASES:
            for i, start in enumerate(settings["starts"]):
                save(event="chain", warmup=warmup, depth=depth, index=i, draws=DRAWS, seed=settings["seeds"][i])
                nuts.run_chain(density, lo, hi, start, seed=settings["seeds"][i], warmup=warmup, draws=DRAWS,
                               inverse_mass=settings["inverse_mass"], step_size=settings["step_size"],
                               target_accept=settings["target_accept"], max_depth=depth, report=lambda r:save(**r))
                print(warmup, depth, i, flush=True)
        save(event="complete", chains=len(CASES)*len(settings["starts"]))


def load_chain(rows, head, i, warmup, depth):
    import arviz as az

    settings = head["settings"]
    require(next(rows) == dict(event="chain", warmup=warmup, depth=depth, index=i, draws=DRAWS,
                              seed=settings["seeds"][i]), "Changed run configuration")
    events = [next(rows) for _ in range(1+warmup+DRAWS)]
    n, stop = 1, 2**depth-1
    for k, row in enumerate(events):
        expected = "initial" if not k else "warmup" if k <= warmup else "draw"
        n += row["steps"]
        require(row["event"] == expected and row["index"] == k and row["evaluations"] == n
                and (1 if k else 0) <= row["steps"] <= stop and 0. <= row["acceptance"] <= 1.
                and np.all(np.isfinite([row["step_size"], row["energy"], row["potential"], *row["theta"]]))
                and row["step_size"] > 0., "Different transition")
    last = next(rows)
    require(last["event"] == "complete" and last["counts"]["ACCEPTED"] == last["evaluations"] == n
            and sum(last["counts"].values()) == n, "Unaccounted evaluations")
    x = np.array([e["theta"] for e in events])
    np.testing.assert_allclose(x[0], settings["starts"][i], rtol=0., atol=1.e-14)
    lo, hi, y, s = map(np.asarray, (settings[k] for k in ("lower", "upper", "observed", "sigma")))
    u = (x-lo)/(hi-lo)
    require(np.all((0. < u) & (u < 1.)), "Unresolved rounding at prior face")
    predicted = head["spectrum"]+(x-head["point"])@np.array(head["jacobian"]).T
    expected = (.5*np.sum(((predicted-y)/s)**2, axis=1)+np.log(s*np.sqrt(2*np.pi)).sum()
                -np.log(u*(1.-u)).sum(axis=1))
    error = float(np.max(abs(expected-[e["potential"] for e in events])))
    require(error < 1.e-7, "Unverified transformed potentials")
    keep = events[-DRAWS:]
    return x[-DRAWS:], dict(steps=n, energy_error=error, warmup_divergences=sum(
            e["diverging"] for e in events[1:-DRAWS]), divergences=sum(e["diverging"] for e in keep),
        limited=sum(e["steps"] == stop for e in keep), retained_cost=sum(e["steps"] for e in keep),
        acceptance=float(np.mean([e["acceptance"] for e in keep])), step_size=keep[0]["step_size"],
        bfmi=float(az.bfmi(np.array([e["energy"] for e in keep]))[0]))


def diagnostics(path):
    import arviz as az
    import analyze_rce_p6_reference_2026_12_15 as reference

    rows = iter(map(json.loads, path.read_text().splitlines()))
    first = next(rows)
    archive = first["archive"].copy()
    for f in (path.resolve(), Path(__file__).resolve(), Path(reference.__file__).resolve()):
        key = str(f.relative_to(ROOT))
        archive.setdefault(key, sha256(f.read_bytes()).hexdigest())
    require(all(sha256((ROOT/k).read_bytes()).hexdigest() == d for k, d in archive.items()), "Input changed")
    r = json.loads(SOURCE.read_text())["rows"][0]
    require(first["source"]["sha256"] == archive[str(SOURCE.relative_to(ROOT))]
            and first["settings"]["seeds"] == [20261221, 20261222, 20261223], "Wrong reference")
    from scipy.special import ndtr

    p, f, j = map(np.asarray, (first["point"], first["spectrum"], first["jacobian"]))
    lo, hi, y, s = map(np.asarray, (first["settings"][k] for k in ("lower", "upper", "observed", "sigma")))
    w = j/s[:, None]
    estimate = p+np.linalg.lstsq(w, (y-f)/s, rcond=None)[0]
    sd = np.sqrt(np.diag(np.linalg.inv(w.T@w)))
    np.testing.assert_allclose(estimate, r["linear_estimate"], rtol=0., atol=3.e-13)
    upper_cdf = ndtr((THRESHOLD-estimate[1])/sd[1])
    lower_cdf = ndtr((lo[1]-estimate[1])/sd[1])
    # The probability difference can be at most the mass in the other tails.
    tails = ndtr((lo-estimate)/sd)+ndtr((estimate-hi)/sd)
    e = upper_cdf-lower_cdf-first["probability"]*r["box_mass"]
    require(-1.e-11 < e < tails[[0, 2]].sum()+1.e-11, "Incorrect boundary probability")
    expected = dict(mean=r["box_mean"], sd=r["box_sd"], covariance=np.array(r["box_covariance"]))
    results = []
    for warmup, depth in CASES:
        arrays, records = zip(*(load_chain(rows, first, i, warmup, depth) for i in range(3)))
        sample = np.asarray(arrays)
        scores = reference.compare(sample, expected)
        near = (sample[:, :, 1] < THRESHOLD).astype(float)
        near_error = float((near.mean()-first["probability"])/az.mcse(near, method="mean"))
        worst = max(abs(t["difference_mcse"]) for t in scores)
        peak = max(float(az.rhat(z, method="rank")) for z in sample.transpose(2, 0, 1))
        ess = {m:min(float(az.ess(z, method=m)) for z in sample.transpose(2, 0, 1))
               for m in ("bulk", "tail")}
        low = min(ess.values())
        diverged = sum(c["divergences"] for c in records)
        limited = sum(c["limited"] for c in records)
        ok = peak < 1.01 and low >= 400 and not diverged and not limited and max(worst, abs(near_error)) < 4.
        results.append(dict(warmup=warmup, depth=depth, chains=records, moments=scores,
            near_probability=float(near.mean()), probability_mcse=near_error, maximum_moment_mcse=worst,
            maximum_rhat=peak, minimum_ess=ess, retained_divergences=diverged, depth_limited=limited,
            calls_per_ess=sum(r["retained_cost"] for r in records)/low,
            passed=bool(ok and min(c["bfmi"] for c in records) >= .3)))
    require(next(rows) == dict(event="complete", chains=12) and next(rows, None) is None, "Incomplete study")
    return dict(schema="exojax.p7-linear-control/1", archive=archive, versions=dict(first["versions"], arviz=az.__version__),
        cases=results, draws=DRAWS, threshold=THRESHOLD, reference_probability=first["probability"],
        evaluations=sum(v["steps"] for r in results for v in r["chains"]), physical_evaluations=0,
        scope="Only the P7 linearized depth model with the original uniform prior. No physical chain or posterior.",
        calibrated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.path)
    else:
        report = diagnostics(args.path)
        if args.output:
            with args.output.open("x") as out:
                print(json.dumps(report, indent=2, allow_nan=False), file=out)
        for r in report["cases"]:
            print(r["warmup"], r["depth"], r["passed"], r["maximum_rhat"], r["minimum_ess"],
                  r["retained_divergences"], r["depth_limited"], r["maximum_moment_mcse"], r["probability_mcse"])
