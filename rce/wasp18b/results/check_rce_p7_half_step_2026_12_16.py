"""Pair three P7 transitions at the same states, momenta and random keys.

Check the restart on the existing sixth draws before computing any new
atmospheres. The new trajectories start at the end of draw six. The only
intentional change for draw seven is the integration step.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
from jax import random
import numpy as np

import check_rce_p7_fixed_2026_12_15 as fixed
import replay_rce_p7_logits_2026_12_16 as logits
from replay_rce_p7_logits_2026_12_16 import STUDY, digest, name, nuts, pilot, require, reviewed, selection, trajectory_audit


PARENT = STUDY/"fixed_6.json"
BANK = STUDY/"requests_fixed_6.json"
SCOPE = "One P7 draw per stream at half step from the six-draw endpoints."


def curvature(plan, bank):
    """Screen for large curvature on each locally affine depth prediction."""
    factor = np.linalg.cholesky(plan["inverse_mass"])
    lo, hi = map(np.array, (plan["lower"], plan["upper"]))
    sigma = np.array(plan["sigma"])

    def potential(z, point, residual, jac):
        theta, prior = nuts.box(z, lo, hi)
        return .5*jnp.sum(((residual+jac@(theta-point))/sigma)**2)-prior

    hessian = jax.jit(jax.hessian(potential))
    rows = []
    for p, (residual, jac) in bank.items():
        u = (p-lo)/(hi-lo)
        scaled = jac*((hi-lo)*u*(1.-u))/sigma[:, None]
        r = residual/sigma
        gn = scaled.T@scaled+np.diag(2*u*(1.-u))
        affine = gn+np.diag((1.-2*u)*(scaled.T@r))
        values = [float(np.linalg.eigvalsh(factor.T@h@factor)[-1])*plan["step_size"]**2 for h in (gn, affine)]
        h = hessian(np.log(u)-np.log1p(-u), np.array(p), residual, jac)
        error = float(np.max(abs(h-affine)/(1.+abs(affine))))
        require(error < 1.e-9, "Changed affine curvature")
        rows.append(dict(point=list(p), gauss_newton=values[0], affine=values[1], hessian_error=error))
    return rows


@contextmanager
def restart(plan, cut, starts):
    """Supply the exact retained logits and the key before the next transition."""
    seeds = plan["seeds"]
    kernel = nuts.hmc

    def key(seed):
        k = random.PRNGKey(seed)
        for _ in range(cut):
            k = random.split(k, 3)[0]
        return k

    def hmc(*args, **kwargs):
        initialize, step = kernel(*args, **kwargs)

        def init(z, *args, rng_key, **kwargs):
            i, = [i for i, seed in enumerate(seeds) if np.array_equal(rng_key, random.PRNGKey(seed))]
            saved = starts[i]
            require(np.max(abs(saved-z)) < 2.e-14, "Changed start")
            return initialize(jnp.asarray(saved), *args, rng_key=key(seeds[i]), **kwargs)

        return init, step

    # Both independent audits still reconstruct the momenta, directions and choices.
    keys = SimpleNamespace(PRNGKey=key, split=random.split, normal=random.normal, uniform=random.uniform,
                           bernoulli=random.bernoulli)
    with patch.object(nuts, "hmc", hmc), patch.object(trajectory_audit, "random", keys), \
            patch.object(selection, "random", keys):
        yield


def setup():
    proof, compact = reviewed(PARENT), reviewed(BANK)
    plan = compact["settings"]
    require(proof["numerical_replay_passed"] and proof["prefix_identical"] and plan["draws"] == 6
            and plan["step_size"] == .48 and not plan["warmup"] and len(plan["seeds"]) == 3
            and compact["archive"][name(PARENT)] == digest(PARENT)
            and proof["kernel_sha256"] == compact["kernel_sha256"] == digest(logits.hmc_util.__file__)
            and not any(plan["observed"]), "Unverified fixed six-draw pilot")
    bank = {tuple(r["point"]): (np.array(r["residual"]), np.array(r["jacobian"])) for r in compact["responses"]}
    require(len(bank) == proof["calls"] == 105, "Missing control")
    controls, endpoints, z = [], [], []
    for i, run in enumerate(compact["runs"]):
        actual, trace = logits.record(plan, i, bank)
        require(actual == run and actual["status"] == "complete", "Changed original path")
        z.append(trace)
    for cut in (5, 6):
        starts = [np.array(run["events"][cut]["theta"]) for run in compact["runs"]]
        locations = [t[proof["trajectories"][i][cut-1]["retained"]] for i, t in enumerate(z)]
        target = dict(plan, starts=np.asarray(starts).tolist(), draws=1, step_size=.48 if cut == 5 else .24)
        with restart(target, cut, locations):
            for i, run in enumerate(compact["runs"]):
                trial = pilot.advance(target, bank, i)
                require(trial["visited"][0] == target["starts"][i], "Different retained start")
                if cut == 6:
                    require(trial["status"] == "pending" and len(trial["visited"]) == 1, "Unexpected new request")
                    endpoints.append(trial["requested"])
                    continue
                before = run["events"][cut]["evaluations"]
                old = run["events"][cut+1]
                require(trial["status"] == "complete" and trial["visited"][1:] == run["visited"][before:]
                        and trial["events"][1] == dict(old, index=1, evaluations=1+old["steps"]),
                        "Restart changed a physical draw")
                tree, = trajectory_audit.check(target, i, trial, bank)
                choice, = selection.check(target, i, trial, bank)["checks"]
                require(tree["retained"] == choice["retained"], "Control selection mismatch")
                controls.append(tree)
    meta, original, files = fixed.experiment()
    require(all(plan[key] == val for key, val in original.items() if key not in ("observed", "draws")),
            "Different physical inputs")
    files.extend(map(fixed.pin, (PARENT, BANK, __file__, logits.__file__, nuts.__file__)))
    target.update(observed=original["observed"], preceding_draws=6, initial_logits=np.array(locations).tolist())
    return meta, target, files, controls, endpoints, curvature(plan, bank)


@contextmanager
def experiment(seconds):
    meta, plan, files, controls, endpoints, screen = setup()

    def settings():
        return meta, plan.copy(), files

    with patch.object(fixed, "SCOPE", SCOPE), fixed.active(seconds), restart(plan, 6, np.array(plan["initial_logits"])), \
            patch.object(fixed.initial, "experiment", settings), patch.object(fixed.trial, "experiment", settings):
        yield controls, endpoints, screen


def measure(args):
    with experiment(args.seconds if args.mode == "run" else None) as (controls, first, screen):
        if args.mode == "plan":
            return dict(schema="exojax.p7-step-control/1", controls=controls, first=first, curvature=screen,
                        archive={name(f): digest(f) for f in (PARENT, BANK, __file__, logits.__file__, fixed.__file__,
                                nuts.__file__, pilot.__file__, trajectory_audit.__file__, selection.__file__)},
                        scope="Restart control and local affine curvature at all 105 physical requests.")
        if args.mode == "run":
            return fixed.initial.run(args.source)
        if args.mode == "review":
            result = fixed.review(args.source)
            saved = fixed.carry.read_rows(args.source)
            require([r["visited"][1] for r in saved[-1]["runs"]] == first, "Changed first leapfrog")
            result.update(schema="exojax.p7-half-step/1", controls=controls, scope=SCOPE)
            return result
        status = fixed.initial.analyze(args.source, partial=True)
        if args.mode == "check":
            return status
        require(status["status"] == "incomplete" and args.output, "Expected unfinished trial and fresh path")
        return fixed.carry.resume("pilot", args.source, args.output, args.seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "check", "resume", "review"))
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 21500 and (args.source or args.mode == "plan"), "Invalid segment")
    result = measure(args)
    if args.mode in ("plan", "review") and args.output:
        with args.output.open("x") as stream:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=stream)
    if isinstance(result, dict):
        print({k: result[k] for k in ("status", "calls", "first", "certified", "spectra", "full_turns") if k in result})
