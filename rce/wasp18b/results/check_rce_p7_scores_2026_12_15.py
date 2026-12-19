"""Test the NUTS score where each pilot deviates most from its starting tangent.

Only the center comes from the original trajectory. Each neighbor uses the
same cold rule and a new physical solution. Check the logit prior and all
121 bins, including proposals absent from the retained samples.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np

import analyze_rce_p7_tangent_2026_12_15 as tangent
import check_rce_p7_current_2026_12_15 as current
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

initial = current.initial
audit = initial.audit
trial = audit.trial
SOURCE = initial.STUDY/"tangent.json"
SCOPE = "Two central differences in each logit coordinate at the largest weighted tangent error in a P7 pilot."


def stencil(design):
    lo, hi, p = (np.array(design[k]) for k in ("lower", "upper", "point"))
    require(lo.shape == hi.shape == p.shape == (3,) and np.all((lo < p) & (p < hi)), "Invalid probe")
    z = np.log(p-lo)-np.log(hi-p)
    scale = (p-lo)*(hi-p)/(hi-lo)
    for i, axis in enumerate(np.eye(3)):
        for factor in (1., .5):
            h = factor*min(.001, .000025/scale[i])
            for sign in (-1, 1):
                x = p.copy()
                x[i] = lo[i]+(hi[i]-lo[i])/(1.+np.exp(-z[i]-sign*h))
                require(lo[i] < x[i] < hi[i] and sign*(x[i]-p[i]) > 0., "Rounded probe")
                yield i, h, x


def batch(design, bank):
    for i in range(3):
        requests = {tuple(p):[axis] for axis, _, p in stencil(design) if axis == i and tuple(p) not in bank}
        if requests:
            require(len(requests) == 4 and len(bank) == 4*i, "Incomplete derivative group")
            return i, requests
    require(len(bank) == 12, "Missing derivative")
    return 3, {}


def inputs(name, source):
    data = read(SOURCE)
    meta, settings, files = current.experiment()
    audited = SOURCE.with_name(name+".json")
    proof = read(audited)
    for k, value in data["archive"].items():
        files.append(pin(verify(dict(path=ROOT/k, sha256=value))))
    for path in (audited, source.resolve(), Path(tangent.__file__)):
        require(pin(path)["sha256"] == data["archive"][str(path.relative_to(ROOT))], "Changed trajectory")
    files.extend(map(pin, (SOURCE, __file__, audit.recovery.__file__)))
    worst = max(data["states"][name], key=lambda r: r["weighted_norm"])
    point = worst["parameters"]
    rows = audit.continuation.read_rows(source)
    shared = {k:settings[k] for k in ("observed", "sigma", "lower", "upper")}
    require(data["schema"] == "exojax.p7-tangent/1" and proof["candidate_data"]
            and proof["numerical_replay_passed"] and rows[-1]["event"] == "complete"
            and proof["archive"][str(source.resolve().relative_to(ROOT))] == pin(source)["sha256"]
            and all(v == rows[0]["settings"][k] for k, v in shared.items()), "Other pilot")
    center, = [r for r in rows if r["event"] == "root" and r["parameters"] == point]
    bank = {}
    for r in rows:
        if r["event"] == "resolved":
            trial.accept(r["points"], r["prediction"], r["response"], r["diagnostics"], bank)
    f, j = bank[tuple(point)]
    require(len(bank) == proof["independent_states"] == len(data["states"][name]), "Missing position")
    return (meta, dict(shared, point=point, name=name, error=worst["weighted_norm"]), files), (center, f, j)


def scores(design, center, raw, bank):
    lo, hi, y, s, p = map(np.array, (design[k] for k in ("lower", "upper", "observed", "sigma", "point")))
    r, f, j = center
    z, u = np.log(p-lo)-np.log(hi-p), (p-lo)/(hi-lo)
    scale = (hi-lo)*u*(1.-u)
    expected = (j/s[:, None]).T@((y-f)/s)*scale+1.-2.*u
    density = tangent.linear_control.density(p, f, j, y, s)
    potential = trial.nuts.transformed(density, lo, hi)
    (_, status), grad = jax.value_and_grad(potential, has_aux=True)(z)
    require(int(status.status) == 0 and jax.config.x64_enabled, "Invalid gradient")
    np.testing.assert_allclose(-grad, expected, atol=1.e-8, rtol=1.e-10)

    def change(x):
        # Use the difference of squares to avoid subtracting log normalizers.
        delta = (bank[tuple(x)][0]-f)/s
        likelihood = ((y-f)/s-.5*delta)@delta
        prior = np.sum(np.log1p((x-p)/(p-lo))+np.log1p((p-x)/(hi-p)))
        return np.r_[np.subtract(raw[tuple(x)]["temperature"], r["temperature"]), delta, likelihood+prior]

    points = list(stencil(design))
    checks = []
    for (i, h, m), (k, g, v) in zip(points[::2], points[1::2], strict=True):
        require((i, h) == (k, g), "Mispair")
        fd = (change(v)-change(m))/(2*h)
        mask = all(raw[tuple(x)]["native"]["convective_mask"] == r["native"]["convective_mask"] for x in (m, v))
        dt = np.array(r["temperature_response"])[:, i]
        df = j[:, i]/s
        a = np.max(abs(fd[:len(dt)]/scale[i]-dt)/(.005+.005*abs(dt)))
        b = np.linalg.norm(fd[len(dt):-1]/scale[i]-df)/max(1., np.linalg.norm(df))
        c = abs(fd[-1]-expected[i])/max(1., abs(expected[i]))
        checks.append(dict(axis=i, logit_step=h, mask_equal=mask, temperature_scaled=float(a),
                           spectrum_relative=float(b), transformed_score=float(expected[i]),
                           finite_score=float(fd[-1]), score_relative=float(c),
                           passed=bool(mask and a <= 1. and b <= 1.e-4 and c <= 1.e-4)))
    return checks


def review(path, experiment, center, partial):
    meta, settings, files = experiment
    samples = audit.continuation.read_rows(path)
    rows = iter(samples)
    first = next(rows)
    report = first["report"]
    keys = ("manifest", "runtime", "sigma", "parameters", "prior_lower", "prior_upper",
            "internal_flux", "observation_sha256")
    require(first["event"] == "model" and first["settings"] == settings and report["scope"] == SCOPE
            and report["inputs"] == files and all(report[k] == meta[k] for k in keys), "Different observation")
    seed = tuple(map(np.array, (first["x"], report["parameters"], first["q"], first["matrix"], first["mask"])))
    nominal = read(trial.job.setup.NOMINAL)["evaluations"][0]
    require(report["control"] == trial.job.control(SimpleNamespace(internal_flux=report["internal_flux"]),
            nominal, seed), "Changed atmospheric seed")
    bank, states, raw, history = {}, [], {}, []
    while True:
        result, pending = batch(settings, bank)
        if not pending:
            break
        row = next(rows, None)
        if row is None and partial:
            return dict(measured=len(bank), trials=len(history), pending=len(pending))
        require(row and row["event"] == "batch" and row["size"] == len(bank) and row["replay"] == result
                and np.array_equal(row["points"], list(pending)) and row["chains"] == list(pending.values()),
                "Changed request")
        history.append(row["points"])
        for p in pending:
            item = next(rows, None)
            if item is None and partial:
                return dict(measured=len(bank), roots=len(states), trials=len(history))
            require(item and item["event"] == "root", "Missing root")
            current.replay(seed, item)
            state = audit.recovery.root(item, np.asarray(p), seed, report["internal_flux"])
            states.append(state)
            raw[p] = item
        z = next(rows, None)
        if z is None and partial:
            return dict(measured=len(bank), roots=len(states), trials=len(history))
        require(z and z["event"] == "resolved" and z["points"] == row["points"], "Different trial")
        trial.accept(z["points"], z["prediction"], z["response"], z["diagnostics"], bank)
    last = next(rows)
    final = last["report"]
    require(last["event"] == "complete" and last["runs"] == result and next(rows, None) is None
            and len(states) == len(bank) == last["evaluations"] and final["scope"] == SCOPE
            and final["inputs"] == files and all(final[k] == meta[k] for k in keys)
            and all(final[k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
                "coefficient_compatibility", "diffgrid_compatibility"))
            and final["coefficient_compatibility"]["reads"] == 672*len(history), "Incomplete experiment")
    checks = scores(settings, center, raw, bank)
    archive = {}
    for record in [*files, report["manifest"], pin(path), pin(audit.continuation.__file__)]:
        key = str(verify(record).relative_to(ROOT))
        require(archive.setdefault(key, record["sha256"]) == record["sha256"], "Model changed")
    return dict(schema="exojax.p7-scores/1", scope=SCOPE, archive=archive, pilot=settings["name"],
                point=settings["point"], weighted_norm=settings["error"], states=states, checks=checks,
                passed=all(row["passed"] for row in checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("name", choices=("conditional", "fixed"))
    parser.add_argument("source", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    experiment, center = inputs(args.name, args.source)
    if args.mode == "plan":
        print(experiment[1]["point"], len(experiment[2]), len(list(stencil(experiment[1]))))
    elif args.mode == "run":
        with current.active(), patch.multiple(initial, SCOPE=SCOPE, experiment=lambda: experiment), \
                patch.object(trial, "batch", batch):
            initial.run(args.path)
    else:
        data = review(args.path, experiment, center, args.output is None)
        if args.output:
            with args.output.open("x") as out:
                print(json.dumps(data, indent=2, allow_nan=False, sort_keys=True), file=out)
        print({k:v for k,v in data.items() if k not in ("states", "archive")})
