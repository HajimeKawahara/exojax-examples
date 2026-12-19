"""Measure the P8 derivative that sets the local C/O uncertainty.

Use the first noisy endpoint and compensate the two nuisance parameters to
minimize the linearized spectral change for a unit C/O displacement.
"""

import argparse
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import check_rce_p8_local_path_2026_12_15 as local
from check_rce_p8_local_path_2026_12_15 import N, ROOT, grid, matched, path, pin, read, require, verify


TAG = "carbon_2026_12_17_122"
PREFIX = "results/rce_p8_"+TAG
# Recompute this direction from the independently recorded endpoint in both CPU checks.
DIRECTION = np.array([-2.1147660937651596, 1., -.16618553713404857])


def direction(a):
    nuisance = a[:, [0, 2]]
    solution, _, rank, _ = np.linalg.lstsq(nuisance, -a[:, 1], rcond=None)
    d = np.array([solution[0], 1., solution[1]])
    v = np.linalg.solve(a.T@a, np.eye(3)[1])
    require(rank == 2 and v[1] > 0. and np.allclose(d, v/v[1], atol=1.e-10, rtol=0.)
            and np.allclose(d, DIRECTION, atol=1.e-10, rtol=0.), "Changed C/O direction")
    return float(np.sqrt(v[1]))


def design():
    import retry_rce_p8_local_recovery_2026_12_16 as retry

    fit = retry.fit
    source = ROOT/(retry.BASE+"recovery_2026_12_15_122_16_p7_request.json")
    files = {str(verify(m).relative_to(ROOT)): m["sha256"] for m in read(source)["history"]}
    tag = "recovery_2026_12_15_122_15"
    old = retry.saved(tag)
    key = retry.BASE+tag+"_verified.json"
    require(pin(ROOT/key)["sha256"] == files[key] and old["layers"] == N and old["root_checks"]["passed"]
            and all(files[k] == v for k, v in old["archive"].items()), "Wrong recovery history")
    previous = retry.BASE+tag+"_p7.npz"
    signal = retry.BASE+local.restarted.tag(N)+"_p7.npz"
    with np.load(ROOT/signal) as z, np.load(ROOT/previous) as last:
        p, f, j, s = last["parameters"][0], last["prediction"][0], last["spectral_jacobian"], last["sigma"]
        require(np.array_equal(s, z["sigma"]), "Different noise scale")
        truth = z["prediction"][0]
    a = path.point(N, p)
    std = direction(j/s[:, None])
    noisy = fit.observations(truth, s)[1][1]
    width = np.subtract(a.config["prior_upper"], a.config["prior_lower"])
    step = np.linalg.lstsq(j*width/s[:, None], (noisy-f)/s, rcond=1.e-10)[0]
    require(np.max(abs(step)) <= 1.e-4 and np.linalg.norm((j*width/s[:, None])@step) <= .001,
            "Unfinished noisy correction")
    inputs = (source, ROOT/key, ROOT/signal, ROOT/previous, retry.__file__, fit.__file__, __file__, *local.FILES)
    history = path.trial.checked.setup.unique_inputs(list(map(pin, inputs)))
    trial = dict(status="pending", requested=p.tolist(), test="compensated carbon", seed=fit.SEED)
    request = path.request(a, trial, history)
    require(request["direction"] == DIRECTION.tolist() and request["model"] == old["model"], "Wrong endpoint")
    return a, request, std, f, j, s, noisy


def inspect(mode):
    from retry_rce_p8_local_recovery_2026_12_16 import response

    a, request, std, f, j, s, noisy = design()

    def controls(anchor, source):
        test = matched.controls(anchor, source)
        test["inputs"] = path.trial.checked.setup.unique_inputs([*test["inputs"], *request["history"]])
        return test

    driver = SimpleNamespace(anchor=lambda: a, request=lambda _: request, controls=controls, grid=grid,
        checked=path.trial.checked, configured=local.configured, audit=matched.audit, __file__=__file__)
    with patch.multiple(path.checks, TAG=TAG, PREFIX=PREFIX, trial=driver):
        if mode == "prepare":
            return path.checks.prepare()
        require(read(ROOT/(PREFIX+"_p7_request.json")) == request, "Changed measurement")
        checked = response(TAG, path.checks.review())
    require(checked["derivative_verified"] and checked["root_checks"]["same_local_mask"]
            and checked["root_checks"]["passed"] and checked["model"] == request["model"], "Invalid derivative")
    with np.load(ROOT/(PREFIX+"_p7.npz")) as z:
        data = z["prediction"]
        steps = grid.dense.STEPS
        expected = [a.p, *[a.p+sign*h*DIRECTION for h in steps for sign in (-1, 1)]]
        require(np.array_equal(z["parameters"], expected) and np.array_equal(z["sigma"], s)
                and np.array_equal(data[0], f) and np.array_equal(z["spectral_jacobian"], j),
                "Changed response or remeasurement")
    tests = []
    r = (f-noisy)/s
    for i, h in enumerate(steps):
        left, right = (data[1+2*i:3+2*i]-f)/s
        measured = (right-left)/(2*h)
        score = float(r@(j@DIRECTION/s))
        error = abs((r+.5*(left+right))@measured-score)/(.005+.005*abs(score))
        curvature = (r@(left+right)+.5*(left@left+right@right))/h**2
        ratio = np.linalg.norm(measured-j@DIRECTION/s)*std
        require(ratio < 1.e-4 and error <= 1., "Directional derivative mismatch")
        tests.append(dict(step=h, fd_std=float(1./np.linalg.norm(measured)), relative_error=float(ratio),
                          score=score, score_error=float(error), directional_curvature=float(curvature)))
    return dict(schema="exojax.p8-carbon-response/1", archive=checked["archive"], layers=N, model=checked["model"],
                point=a.p.tolist(), root=checked["root_checks"], direction=DIRECTION.tolist(), local_std=std,
                tests=tests, scope="The local C/O slope at the first noisy endpoint. Curvature is diagnostic.")


if __name__ == "__main__":
    with patch.object(grid, "DIRECTION", DIRECTION):
        if "--mode" in sys.argv:
            # Execute the unchanged physical driver with the same provenance list as the audit.
            with patch.object(path, "FILES", [__file__, *path.FILES]):
                runpy.run_path(local.__file__, run_name="__main__")
        else:
            parser = argparse.ArgumentParser(description=__doc__)
            parser.add_argument("action", choices=("prepare", "review"))
            parser.add_argument("--output", type=Path)
            args = parser.parse_args()
            require(not args.output or args.action == "review", "Review before saving")
            with patch.object(local, "FILES", [__file__, *local.FILES]):
                report = inspect(args.action)
            if args.output:
                with args.output.open("x") as out:
                    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), file=out)
            print({k: report[k] for k in ("prepared", "tag", "local_std", "tests") if k in report})
