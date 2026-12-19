"""Probe one short numerical NUTS path at the measured P8 candidate.

Recompute even the initial position after the floating point logit round trip.
All requests start from the same P7 temperatures and correction matrix. The
P7 spectrum in each pass is an independent replay at its original parameters.
The trajectory uses only the newly equilibrated P8 spectrum and derivative.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import analyze_rce_p8_pressure_2026_12_15 as pressure
from analyze_rce_p8_pressure_2026_12_15 import ROOT, checks, pin, read, require, trial, verify

grid, matched = trial.grid, trial.matched
FILES = [*trial.FILES, pressure.__file__, checks.__file__, __file__]
METRIC = ROOT/"mceg/studies/wasp18b/metrics.json"
SCHEMA = "exojax.p8-candidate-path/1"


def point(n, p):
    """Keep the physical identity at the requested coordinates."""
    a = trial.anchor(n)
    lower, upper = [np.asarray(a.config[k]) for k in ("prior_lower", "prior_upper")]
    p = np.asarray(p)
    require(p.shape == (3,) and np.all((p >= lower+1.e-5) & (p <= upper-1.e-5)),
            "Finite difference probes leave the prior. Review this request.")
    a.reference, a.p = a.p, p
    a.target["fixed_parameters"] = p.tolist()
    identity = trial.checked.common.corrected.fingerprint(a.target, read(trial.checked.common.MODEL))
    require(identity["descriptor"]["base_model"]["descriptor"]["parameters"] == p.tolist(),
            "Changed physical input")
    a.saved["model_fingerprint"] = identity
    return a


def request(a, prefix, history):
    return dict(trial.request(a), schema=SCHEMA, reference_parameters=a.reference.tolist(),
                trajectory=prefix, history=history)


def load(path, spectral=False):
    data = read(path)
    trajectory = data["trajectory"]
    for item in data["history"]:
        verify(item)
    a = point(data["layers"], trajectory["requested"])
    require(trajectory["status"] == "pending" and data == request(a, trajectory, data["history"]),
            "Changed request")
    if spectral:
        # The binned predictions use the actual parameters recorded in the root.
        # Only the check spectrum for the previous P7 column uses a.p here.
        a.p = a.reference
    return a


@contextmanager
def configured(spectral=False):
    with trial.configured(), patch.object(matched, "load", load), \
            patch.multiple(grid, load=lambda path: load(path, spectral), FILES=FILES,
                           SCHEMA=SCHEMA+"-root", RESPONSE=SCHEMA+"-spectrum"):
        yield


def settings(a):
    metric = read(METRIC)
    require(metric["selected"]["method"] == "covariance" and metric["selected"]["step"] == .48,
            "Changed metric selection")
    return dict(starts=[a.p.tolist()], lower=a.config["prior_lower"], upper=a.config["prior_upper"],
                observed=a.observed.tolist(), sigma=a.sigma.tolist(), seeds=[20270111],
                warmup=0, draws=1, max_depth=2, step_size=.12, target_accept=.85,
                inverse_mass=metric["matrices"]["covariance"])


def replay(plan, measured):
    import physical_nuts

    calls = 0

    def provider(p):
        nonlocal calls
        if calls == len(measured):
            raise physical_nuts.NeedEvaluation(p)
        expected, prediction, jac = measured[calls]
        require(np.array_equal(p, expected), "Changed physical leaf")
        calls += 1
        return prediction, jac

    opts = {k: plan[k] for k in ("warmup", "draws", "max_depth", "step_size", "target_accept", "inverse_mass")}
    result = physical_nuts.trajectory(provider, plan["observed"], plan["sigma"],
        np.asarray(plan["lower"]), np.asarray(plan["upper"]), np.asarray(plan["starts"][0]),
        seed=plan["seeds"][0], **opts)
    require(calls == len(measured), "Unused response")
    return result


def verify_tree(plan, measured, result):
    import selection
    import trajectory_audit

    bank = {tuple(p): (f, j) for p, f, j in measured}
    tree, = trajectory_audit.check(plan, 0, result, bank)
    weights = selection.check(plan, 0, result, bank)
    check, = weights["checks"]
    require((tree["retained"], tree["moved"], tree["steps"]) ==
            (check["retained"], check["moving"], check["choices"]), "Selection audit failed")
    return tree, weights

def advance(n, count, prepare):
    import likelihood
    import numpyro
    import nuts
    import physical_nuts
    import selection
    import trajectory_audit
    from numpyro.infer import hmc_util

    require(n in trial.LAYERS and count in range(5), "Specify the candidate grid and response count")
    a, original, evidence, archive = pressure.evaluate(n)
    require(evidence["after_equilibration"]["derivative_verified"]
            and numpyro.__version__ == "0.19.0", "Missing candidate reference")
    plan = settings(a)
    measured, reports = [], []
    for path in [METRIC, *FILES, *[m.__file__ for m in (likelihood, nuts, physical_nuts, selection, trajectory_audit)]]:
        f = Path(path).resolve()
        digest = pin(f)["sha256"]
        require(archive.setdefault(str(f.relative_to(ROOT)), digest) == digest, "Conflicting program")

    for i in range(count+1):
        result = replay(plan, measured)
        if result["status"] == "complete":
            require(i == count and not prepare, "Unexpected end of trajectory")
            tree, weights = verify_tree(plan, measured, result)
            return dict(schema=SCHEMA, archive=archive, layers=n, settings=plan, run=result,
                        tree=tree, selection=weights, measurements=reports, numpyro=numpyro.__version__,
                        kernel_sha256=pin(hmc_util.__file__)["sha256"],
                        scope="One numerical tree with fixed geometry, timing and supplied errors.",
                        posterior_validated=False, hmc_ready=False)

        require(i < 4, "Too many leaves")
        b = point(n, result["requested"])
        history = [dict(path=str(ROOT/k), sha256=v) for k, v in sorted(archive.items())]
        expected = request(b, result, history)
        name = f"candidate_path_2026_12_15_{n}_{i}"
        prefix = "results/rce_p8_"+name
        path = ROOT/(prefix+"_p7_request.json")

        def controls(item, path):
            test = matched.controls(item, path)
            test["inputs"] = trial.checked.setup.unique_inputs([*test["inputs"], *map(pin, FILES), *history])
            return test

        driver = SimpleNamespace(anchor=lambda: b, request=lambda _: expected, controls=controls, checked=trial.checked,
            configured=configured, audit=matched.audit, grid=grid, __file__=__file__)
        with patch.multiple(checks, TAG=name, PREFIX=prefix, trial=driver):
            if i == count:
                require(prepare, "Incomplete path")
                return checks.prepare()
            require(read(path) == expected, "Different numerical trajectory")
            validated = checks.review()
        require(validated["derivative_verified"] and validated["model"] == expected["model"],
                "Unverified corrected position")
        for k, v in validated["archive"].items():
            require(archive.setdefault(k, v) == v, "Changed physical record")
        root = read(ROOT/(prefix+"_p7_root.json"))
        spec = read(ROOT/(prefix+"_p7.json"))
        require(root["request"] == spec["request"] == pin(path) and root["layers"] == spec["layers"] == n,
                "Wrong pressure calculation")
        with np.load(verify(spec["measurements"])) as z:
            p, t, dt = z["parameters"][0], z["temperature_K"][0], z["temperature_response"]
            f, j = z["prediction"][0], z["spectral_jacobian"]
        require(np.array_equal(p, b.p) and np.array_equal(p, root["fixed_parameters"]), "Wrong column")
        info = dict(parameters=p.tolist(), model=expected["model"], derivative_verified=True,
                    active=np.flatnonzero(root["points"][0]["mask"]).tolist(),
                    chi_square=float(np.sum(((f-a.observed)/a.sigma)**2)),
                    root=validated["root_checks"], spectrum=validated["resolved_checks"])
        if i == 0:
            temp, deriv, ref, jac = original
            changed = np.asarray(evidence["after_equilibration"]["changed_interfaces"], dtype=int)
            mask = a.mask.copy()
            mask[changed-1] = ~mask[changed-1]
            require(info["active"] == np.flatnonzero(mask).tolist()
                    and np.max(abs(p-a.p)) < 1.e-14 and np.max(abs(t-temp)) < .05
                    and np.max(abs(dt-deriv)/(.005+.005*abs(deriv))) <= 1.
                    and np.max(abs((f-ref)/a.sigma)) < 1.e-6
                    and np.max(np.linalg.norm((j-jac)/a.sigma[:, None], axis=0)
                        /np.maximum(1., np.linalg.norm(jac/a.sigma[:, None], axis=0))) < 1.e-4,
                    "Independent initial measurement did not agree")
        else:
            require(info["active"] == reports[0]["active"], "Investigate the active set change")
        reports.append(info)
        measured.append((p, f, j))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "run", "audit-root", "spectrum", "audit-spectrum", "review"),
                        required=True)
    parser.add_argument("--layers", type=int, choices=trial.LAYERS)
    parser.add_argument("--count", type=int, choices=range(5))
    parser.add_argument("--branch", choices=("p7",))
    for name in ("request", "source", "audit", "output", "stop-file"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--max-seconds", type=float, default=10800)
    args = parser.parse_args()
    if args.mode == "prepare":
        print(advance(args.layers, args.count, True))
    elif args.mode == "review":
        data = advance(args.layers, args.count, False)
        with args.output.open("x") as out:
            print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False), file=out)
        print(data["tree"])
    else:
        with configured(args.mode == "spectrum"):
            if args.mode == "run":
                grid.execute(args, grid.SCHEMA, matched.run, FILES)
            elif args.mode == "spectrum":
                grid.execute(args, grid.RESPONSE, grid.spectrum, FILES)
            else:
                audit = matched.audit if args.mode == "audit-root" else grid.audit_spectrum
                proof = audit(args.source)
                with args.output.open("x") as out:
                    print(json.dumps(dict(proof, status="complete", hmc_ready=False),
                                     indent=2, allow_nan=False), file=out)
