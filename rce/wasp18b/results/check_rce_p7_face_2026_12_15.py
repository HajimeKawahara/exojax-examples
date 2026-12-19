"""Compare the local constrained mode and mean against nonlinear P7 fits.

Reuse the measured conditional solver with a deterministic request list.
Evaluate a new atmosphere at every new point. All bounds, the physical
branch rule, the full response and the input observation remain fixed.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import least_squares

import analyze_rce_p7_bank_2026_12_15 as face
import analyze_rce_p7_geometry_2026_12_15 as local
import check_rce_p7_current_2026_12_15 as current
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

initial = current.initial
audit = initial.audit
trial = audit.trial
SOURCE = local.STUDY/"geometry.json"
SCOPE = "Conditional nonlinear fits at the original C/O boundary. No posterior inference."
STEPS = (0., 5.e-5, 1.e-4, 2.e-4)
DIRECTION = np.array([0., 1., 0.])


class Pending(Exception):
    """A measurement is required before taking the next step."""


def experiment():
    meta, settings, files = current.experiment()
    data = read(SOURCE)
    require(data["observations"] == meta["observation_sha256"] and not data["rows"][0]["signs"]
            and data["prior_lower"] == settings["lower"] and data["prior_upper"] == settings["upper"]
            and not data["physical_likelihood_changed"] and not data["joint_prior_assumed"],
            "Inconsistent local model")
    for key, digest in data["archive"].items():
        files.append(pin(verify(dict(path=ROOT/key, sha256=digest))))
    files.extend(map(pin, (SOURCE, __file__, local.__file__, face.__file__)))
    design = {k:settings[k] for k in ("observed", "sigma", "lower", "upper")}
    positions = [data["rows"][0][k] for k in ("box_mode", "box_mean")]
    require(positions[0][1] == design["lower"][1] < positions[1][1], "Different test face")
    return meta, dict(design, starts=positions, scipy=scipy_version), files


def batch(design, bank):
    lo, hi, y, s = map(np.asarray, (design[k] for k in ("lower", "upper", "observed", "sigma")))
    requests, fits = {}, []

    def supply(p, label):
        require(np.all((lo <= p) & (p <= hi)), "Request outside the original prior")
        if tuple(p) not in bank:
            requests.setdefault(tuple(p), []).append(label)
            raise Pending
        f, j = bank[tuple(p)]
        return (f-y)/s, j/s[:, None]

    for i, start in enumerate(design["starts"]):
        visits = []

        def provider(p):
            if not visits or visits[-1] != p.tolist():
                visits.append(p.tolist())
            return supply(p, i)

        record = dict(path=visits, pending=True)
        fits.append(record)
        try:
            fit = least_squares(lambda x:provider(x)[0], start, jac=lambda x:provider(x)[1],
                                bounds=(lo, hi), method="dogbox", x_scale="jac", max_nfev=12,
                                gtol=1.e-5, ftol=1.e-9, xtol=1.e-8)
        except Pending:
            continue
        score = -(fit.jac.T@fit.fun)
        projected = np.where((fit.x == lo) & (score < 0.) | (fit.x == hi) & (score > 0.), 0., score)
        normalized = abs(projected)/np.linalg.norm(fit.jac, axis=0)
        record.update(pending=False, x=fit.x.tolist(), status=int(fit.status), score=score.tolist(),
                      standardized_score=normalized.tolist(), chi_square=float(fit.fun@fit.fun),
                      passed=bool(fit.success and max(normalized) < .001))
    stencils = [design["starts"][0]]
    if not any(v["pending"] for v in fits) and fits[0]["x"] != stencils[0]:
        stencils.append(fits[0]["x"])
    for k, point in enumerate(stencils):
        for h in STEPS[1:]:
            try:
                supply(point+h*DIRECTION, k+len(fits))
            except Pending:
                pass
    return dict(fits=fits, stencils=stencils), requests


def run(path):
    with current.active(), patch.multiple(initial, SCOPE=SCOPE, experiment=experiment), patch.object(trial, "batch", batch):
        initial.run(path)


def analyze(path, partial=False):
    meta, settings, files = experiment()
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
    model = read(trial.job.setup.SAVED)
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
            states.append(dict(state, energy=audit.energy.rates(item, model)))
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
    obs, _, _ = local.trial.inputs()
    base, f0, j0, _ = local.trial.center(obs)
    y, s = np.asarray(settings["observed"]), np.asarray(settings["sigma"])
    np.testing.assert_array_equal(y, obs.fp_fs)
    np.testing.assert_array_equal(s, obs.uncertainty)
    for item, (p, (f, j)) in zip(states, bank.items(), strict=True):
        predicted = f0+j0@(p-base)
        delta = (predicted-f)/s
        residual = (f-y)/s
        request = tuple(item["parameters"])
        require(request == p, "Different response")
        value = float(residual@residual)
        item.update(chi_square=value, linear_chi_square=float(np.sum(((predicted-y)/s)**2)),
                    linear_error_sigma=float(np.linalg.norm(delta)),
                    score=(-(j/s[:, None]).T@residual).tolist())
    checks = []
    for p in result["stencils"]:
        values = []
        for h in STEPS:
            key = tuple(p+h*DIRECTION)
            f, j = bank[key]
            values.append(dict(raw[key], prediction=f, response=j, direction=DIRECTION, step=h))
        checks.append(face.differences(values, s, y))
    fits = result["fits"]
    difference = np.abs(np.subtract(fits[0]["x"], fits[1]["x"]))
    ok = all(r["passed"] for r in fits) and all(r["passed"] for pair in checks for r in pair)
    archive = {}
    for source in [*files, report["manifest"], *map(pin, (path, audit.recovery.__file__, *audit.energy.FILES))]:
        key = str(verify(source).relative_to(ROOT))
        require(archive.setdefault(key, source["sha256"]) == source["sha256"], "Unexpected model change")
    return dict(result, schema="exojax.p7-face/1", archive=archive, starts=settings["starts"],
                differences=checks, separation=difference.tolist(), states=states, batches=len(history),
                common_fit=bool(ok and np.max(difference) < .001), scope=SCOPE, posterior=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        meta, settings, files = experiment()
        print(batch(settings, {}), len(files))
    elif args.action == "run":
        run(args.path)
    else:
        result = analyze(args.path, args.output is None)
        if args.output:
            with args.output.open("x") as out:
                print(json.dumps(result, indent=2, allow_nan=False), file=out)
        print({k:v for k, v in result.items() if k not in ("archive", "states", "fits")})
