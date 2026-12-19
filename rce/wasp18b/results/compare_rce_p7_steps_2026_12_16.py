"""Check and compare the same seventh transition at two fixed step sizes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

import check_rce_p7_half_step_2026_12_16 as paired
from check_rce_p7_half_step_2026_12_16 import STUDY, digest, logits, name, require, restart, reviewed


FULL = STUDY/"fixed_8.json"
REQUESTS = STUDY/"requests_fixed_8.json"
HALF = STUDY/"half_step.json"


def isolate(run, cut):
    """Extract the exact requests and transition fields for a single restart."""
    start, finish = run["events"][cut:cut+2]
    first, end = start["evaluations"], finish["evaluations"]
    require(finish["event"] == "draw" and end-first == finish["steps"], "Incomplete transition")
    return ([start["theta"], *run["visited"][first:end]],
            dict(finish, index=1, evaluations=end-first+1))


def increments(plan, bank, points, z, directions):
    """Recover the Hamiltonian change on each edge from its two endpoint scores."""
    inverse_mass, h = np.array(plan["inverse_mass"]), plan["step_size"]
    width = np.subtract(plan["upper"], plan["lower"])
    y, s = map(np.array, (plan["observed"], plan["sigma"]))
    values, score, carbon = [], [], []
    for theta, q in zip(points, z, strict=True):
        f, jac = bank[tuple(theta)]
        r, u = (f-y)/s, expit(q)
        values.append(.5*(r@r)+np.logaddexp(q, 0.).sum()+np.logaddexp(-q, 0.).sum())
        jacobian_term = width*u*(1.-u)*(jac.T@(r/s))
        score.append(jacobian_term+2.*u-1.)
        carbon.append(float(jacobian_term[1]))
    # The two sides of the tree both start at state zero.
    edges, errors, records = {1: 0, -1: 0}, [0.], []
    for level, direction in enumerate(directions):
        for _ in range(min(2**level, len(points)-len(errors))):
            i, j = edges[direction], len(errors)
            delta, a, b = z[j]-z[i], score[i], score[j]
            # The momentum after the first half kick is M @ delta / (+/- h).
            work = values[j]-values[i]-.5*delta@(a+b)
            kick = h**2/8.*(b@inverse_mass@b-a@inverse_mass@a)
            errors.append(errors[i]+work+kick)
            records.append(dict(source=i, target=j, direction=direction, carbon=points[j][1],
                                carbon_logits=[float(z[i, 1]), float(z[j, 1])],
                                carbon_likelihood_gradient=carbon[j],
                                work_error=float(work), kick_change=float(kick),
                                change=float(work+kick), cumulative=float(errors[j])))
            edges[direction] = j
    require(len(errors) == len(points), "Incomplete expansion directions")
    return records


def transition(plan, i, bank, expected, draw):
    """Repeat all measured requests and audit the turn and random choices."""
    actual, trace = logits.record(plan, i, bank)
    require(actual["status"] == "complete" and actual["visited"] == expected
            and actual["events"][1] == draw and not draw["diverging"], "Different transition")
    trees, choices, info = logits.inspect(plan, i, actual, bank)
    tree, = trees
    choice, = choices["checks"]
    require(tree["retained"] == choice["retained"] and np.array_equal(trace[0], plan["initial_logits"][i]),
            "Wrong initial logit or retained position")
    edges = increments(plan, bank, expected, trace, tree["directions"])
    errors = np.array([e["cumulative"] for e in edges])
    require(abs(np.max(abs(errors))-tree["maximum_energy_error"]) < 1.e-8
            and abs(np.exp(np.minimum(0., -errors)).mean()-draw["acceptance"]) < 1.e-8,
            "Inconsistent energy increments")
    return dict(tree=tree, offsets=info, edges=edges, selected=draw["theta"], starting_state=actual["events"][0],
                minimum_margin=choices["minimum_margin"], first_proposal=expected[1])


def same_time(full, half):
    """Match equal integration times, up to the shorter path on each side."""
    matched = []
    for sign in (-1, 1):
        x, y = [[e for e in path["edges"] if e["direction"] == sign] for path in (full, half)]
        for i, (left, right) in enumerate(zip(x, y[1::2]), 1):
            matched.append(dict(time=sign*.48*i, full=left["target"], half=right["target"]))
    return matched


def compare(path):
    full, requests, half = map(reviewed, (FULL, REQUESTS, HALF))
    require(requests["archive"][name(FULL)] == digest(FULL) and requests["replay"]["exact_events"]
            and digest(path) == half["archive"][name(path)] and half["numerical_replay_passed"]
            and full["kernel_sha256"] == half["kernel_sha256"] == digest(logits.hmc_util.__file__),
            "Different source or kernel")
    rows = paired.fixed.carry.read_rows(path)
    plan, runs = rows[0]["settings"], rows[-1]["runs"]
    require(rows[-1]["event"] == "complete" and plan["preceding_draws"] == 6
            and plan["step_size"] == .24 and full["settings"]["step_size"] == .48
            and len(runs) == len(requests["runs"]) == 3 and plan["draws"] == 1
            and all(plan[k] == full["settings"][k] for k in ("lower", "upper", "sigma", "max_depth",
                    "target_accept", "seeds", "inverse_mass", "warmup"))
            and full["observation_sha256"] == half["observation_sha256"], "Different measured targets")
    fresh = {}
    for r in rows:
        if r["event"] == "resolved":
            paired.fixed.trial.accept(r["points"], r["prediction"], r["response"], r["diagnostics"], fresh)
    earlier = {tuple(r["point"]): (np.array(r["residual"]), np.array(r["jacobian"])) for r in requests["responses"]}
    original = dict(plan, observed=[0.]*121, step_size=.48)
    checks = []
    with restart(plan, 6, np.array(plan["initial_logits"])):
        for i, (raw, control) in enumerate(zip(runs, requests["runs"], strict=True)):
            start = tuple(plan["starts"][i])
            f, j = fresh[start]
            residual, reference = earlier[start]
            require(np.array_equal(f-plan["observed"], residual) and np.array_equal(j, reference),
                    "Different initial spectrum or action")
            a = transition(original, i, earlier, *isolate(control, 6))
            b = transition(plan, i, fresh, *isolate(raw, 0))
            before, after = a.pop("starting_state"), b.pop("starting_state")
            require(before == dict(after, step_size=.48), "Changed initial state")
            for item, ref in ((a, full["trajectories"][i][6]), (b, half["trajectories"][i][0])):
                require(all(item["tree"][k] == ref[k] for k in ("acceptance", "steps", "directions", "moved",
                        "turned", "step_size")), "Different physical tree")
            checks.append(dict(start=list(start), full=a, half=b, matched=same_time(a, b)))
    inputs = (FULL, REQUESTS, HALF, path, paired.__file__, logits.__file__, __file__)
    return dict(schema="exojax.p7-step-comparison/1", archive={name(p): digest(p) for p in inputs},
                pairs=checks, scope="Three paired seventh draws with fixed initial phase space points.",
                posterior_validated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = compare(args.path)
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(data, sort_keys=True, allow_nan=False, indent=2), file=out)
    for item in data["pairs"]:
        print([(item[k]["tree"]["steps"], item[k]["tree"]["maximum_energy_error"]) for k in ("full", "half")])
