"""Extend the matched pressure solve and reuse its central secant matrix locally.

The P7 anchor and the physical tests stay fixed. A secant matrix only
proposes nonlinear corrections and preconditions the fresh P8 actions.
Every new request starts from the prescribed P7 anchor.
"""

import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import retry_rce_p8_quadrature_2026_12_15 as weights
from retry_rce_p8_quadrature_2026_12_15 import ROOT, pin, read, require, pressure, trial, verify

SIMPLE = weights.evaluate
TAG = pressure.tag
ORIGINAL = trial.matched.correct
FILES = [*weights.FILES, __file__]
IMPLICIT = trial.grid.joint.response.implicit
LIMIT = 96


def correct(a, x, p, evaluate, engine, checkpoint, row, *, limit=LIMIT):
    """Carry the final center preconditioner into each of its four probes."""
    row.update(parameters=p.tolist(), path=[])
    matrix, mask = a.jac.copy(), a.mask.copy()
    for i in range(limit):
        t = np.exp(x)
        q = evaluate(x, p)
        if i:
            du = x-previous
            if du@du > 0.:
                matrix += np.outer(q-last-matrix@du, du)/(du@du)
        step, mask = trial.matched.dense.branch.active_step(q, matrix, mask)
        error = float(max(abs(t*step)))
        ok = bool(error <= 2.e-8 and np.array_equal(engine.candidate_mask(q), mask)
                  and engine.state_metrics(x, q, a.t, a.saved["temperature_range_K"])["strict_candidate"])
        row["path"].append(dict(x=x.tolist(), q=q.tolist(), mask=mask.tolist(), error_K=error, converged=ok))
        checkpoint(f"correct_{row['index']}_{i}_{error:.3g}")
        if ok:
            row.update(temperature_K=t.tolist(), mask=mask.tolist())
            if row["index"] == 0:
                a.jac = matrix
            return
        previous, last = x, q
        x = x+step/max(1., np.max(abs(step))/.04)
    raise ValueError("No certified matched-grid equilibrium")


def diagnose(n):
    """Replay all failed corrections using both loop implementations."""
    name = weights.TAG if n == 32 else TAG(n)
    base = "results/rce_p8_"+name
    archive = {}

    def register(item):
        path = verify(item)
        require(archive.setdefault(str(path.relative_to(ROOT)), item["sha256"]) == item["sha256"],
                "Conflicting source")
        return path

    status = read(register(pin(ROOT/(base+"_status.json"))))
    plan = read(register(status["plan"]))
    root = read(register(pin(ROOT/(base+"_p7_root.json"))))
    a = trial.anchor(n)
    require(status["status"] == root["status"] == "failed" and status["active_stage"] == "p7_root"
            and not status["completed_stages"] and root["layers"] == n
            and root["error"] == "ValueError: No certified matched-grid equilibrium"
            and read(register(root["request"])) == trial.request(a)
            and plan["requests"]["p7"] == root["request"]
            and root["model_fingerprint"] == a.saved["model_fingerprint"], "Unexpected interruption")
    for item in [*plan["inputs"], *map(pin, FILES)]:
        register(item)
    if n == 32:
        require(root["quadrature"] == [dict(old=16, new=64, species=8)], "Different weights")
    point, = root["points"]
    path = point["path"]
    require(len(path) == 32 and root["fixed_temperature"] == path[0]["q"], "Incomplete attempt")
    engine = trial.checked.common.corrected.load_physics().engine
    for solver in (ORIGINAL, partial(correct, limit=32)):
        values = iter(path)
        row = dict(index=0)

        def residual(x, p):
            item = next(values)
            require(np.array_equal(x, item["x"]) and np.array_equal(p, a.p), "Changed physical state")
            return np.array(item["q"])

        try:
            solver(a, a.x, a.p, residual, engine, lambda _: None, row)
        except ValueError as error:
            require(str(error) == "No certified matched-grid equilibrium" and row == point
                    and next(values, None) is None, "Different replay")
        else:
            raise ValueError("Unexpected success")
    flux = [max(abs(np.array(r["q"])[:n+1][np.r_[True, ~np.array(r["mask"])]])) for r in path]
    return dict(schema="exojax.p8-correction-budget/1", layers=n, archive=archive, request=root["request"],
                steps_K=[r["error_K"] for r in path], flux_cgs=flux, active=[sum(r["mask"]) for r in path],
                prefix_identical=True, root_verified=False, new_budget=LIMIT)


def implicit(t, reference, forcing, action):
    return IMPLICIT(t, reference, forcing, action, budget=len(t)+3)


@contextmanager
def configured():
    with patch.object(trial.matched, "correct", correct), \
            patch.object(trial.grid.joint.response, "implicit", implicit), trial.configured():
        yield


def audit(path):
    saved = read(path)
    review = weights.audit if saved["layers"] == 32 else trial.matched.audit
    result = review(path)
    require(all(pin(f) in saved["inputs"] for f in FILES), "Different pressure driver")
    return dict(result, steps=[len(r["path"]) for r in saved["points"]], budget=LIMIT)


def tag(n):
    return TAG(n)+"_secant"


def evaluate(n, prepare=False, *, extended):
    if n not in extended:
        return SIMPLE(n, prepare)

    def controls(a, path):
        test = trial.matched.controls(a, path)
        with patch.object(trial.matched, "correct", correct):
            alternate = trial.matched.controls(SimpleNamespace(**vars(a)), path)
        require(alternate["controls_passed"] and test["error_K"] == alternate["error_K"]
                and test["steps"] == alternate["steps"], "Different affine solve")
        test["inputs"] = trial.checked.setup.unique_inputs([*test["inputs"], *map(pin, FILES)])
        return dict(test, extended=alternate["normalized_response_error"], correction_budget=LIMIT)

    api = SimpleNamespace(**dict(vars(trial), __file__=__file__, configured=configured,
                                 matched=SimpleNamespace(controls=controls, audit=audit)))
    with patch.multiple(pressure, trial=api, tag=tag):
        return weights.ORIGINAL(n, prepare)


def main(args):
    if args.mode == "diagnose":
        return diagnose(args.layers[0])
    if args.mode == "prepare":
        n, = args.layers
        print(evaluate(n, True, extended=[n]))
        return
    if args.mode in ("review", "profiles", "fits"):
        solver = partial(evaluate, extended=args.extended)
        with patch.object(weights, "evaluate", solver):
            return weights.main(args)
    with configured():
        grid = trial.grid
        if args.mode == "run":
            run = weights.run if read(args.request)["layers"] == 32 else trial.matched.run
            grid.execute(args, trial.SCHEMA, run, FILES)
        elif args.mode == "spectrum":
            grid.execute(args, trial.RESPONSE, grid.spectrum, FILES)
        else:
            review = audit if args.mode == "audit-root" else grid.audit_spectrum
            return dict(review(args.source), status="complete", hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("diagnose", "prepare", "run", "audit-root", "spectrum",
                        "audit-spectrum", "review", "profiles", "fits"), required=True)
    parser.add_argument("--layers", type=int, nargs="+", choices=trial.LAYERS)
    parser.add_argument("--extended", type=int, nargs="+", choices=trial.LAYERS, default=[32])
    parser.add_argument("--branch", choices=("p7",))
    for name in ("request", "source", "audit", "output", "stop-file"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--max-seconds", type=float, default=10800)
    args = parser.parse_args()
    report = main(args)
    if report is not None:
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=stream)
        print(report.get("schema"), report.get("all_responses_verified"), report.get("completed_grids"))
