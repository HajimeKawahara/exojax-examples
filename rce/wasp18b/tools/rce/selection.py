"""Audit NUTS selection on completed physical trees in NumPyro 0.19.

Use only the stored positions and gradients to recover leaf momenta.
Call after checking the dynamics, U-turns and numerical guards separately.
The short experiments have zero or one step size update and fixed mass.
"""

from jax import random
import numpy as np
from scipy.special import expit


def check(plan, index, run, bank, *, likelihood=None):
    """Replay weighted selection, including exclusion of a turning subtree."""
    if run["status"] != "complete" or plan["warmup"] not in (0, 1):
        raise ValueError("Expected a completed short pilot")
    lo, hi, metric = (np.asarray(plan[k]) for k in ("lower", "upper", "inverse_mass"))
    mass = np.linalg.inv(metric)
    factor = np.linalg.cholesky(mass)
    points = np.asarray(run["visited"])
    z = np.log(points-lo)-np.log(hi-points)
    step = float(plan["step_size"])
    key = random.split(random.PRNGKey(plan["seeds"][index]), 3)[0]

    def energy(i, momentum, h=0.):
        p = points[i]
        f, j = bank[tuple(p)]
        if likelihood is None:
            sigma = np.asarray(plan["sigma"])
            d = (np.asarray(plan["observed"])-f)/sigma
            ll = -.5*np.sum(d*d+np.log(2*np.pi*sigma*sigma))
            score = np.asarray(j).T@(d/sigma)
        else:
            ll, score = likelihood(p, f, j)
        u = (p-lo)/(hi-lo)
        g = 2.*u-1.-score*(hi-lo)*u*(1.-u)
        r = momentum-.5*h*g
        return float(-ll-np.sum(np.log(u*(1.-u)))+.5*r@metric@r), r

    def turned(momenta):
        # A completed pair, quartet or larger binary block can end a subtree.
        n, k = len(momenta), 2
        while n % k == 0:
            a, b = momenta[-k], momenta[-1]
            v = metric @ (np.sum(momenta[-k:], axis=0)-.5*(a+b))
            if min(a@v, b@v) <= 0.:
                return True
            k *= 2
        return False

    margins, checks = [], []

    def choose(key, probability):
        x = float(random.uniform(key, dtype=np.float64))
        margins.append(abs(probability-x))
        return x < probability

    start, *events, final = run["events"]
    if (not events or start["step_size"] != step or final["evaluations"] != len(points) or
            len(events) != plan["warmup"]+plan["draws"]):
        raise ValueError("Unexpected adaptation or path length")
    cursor, current = 1, 0
    for i, event in enumerate(events):
        key, noise, tree = random.split(key, 3)
        r = factor @ np.asarray(random.normal(noise, lo.shape))
        base = energy(current, r)[0]
        left = right = retained = current
        total = 0.
        end = cursor+event["steps"]
        if end <= cursor or end > len(points) or event["diverging"] or end != event["evaluations"]:
            raise ValueError("Invalid transition")
        values, blocked = [], False
        for level in range(plan["max_depth"]):
            tree, flip, draw = random.split(tree, 3)
            forward = bool(random.bernoulli(flip))
            h = step if forward else -step
            edge = right if forward else left
            leaf, merge = random.split(draw)
            weight = -np.inf
            momenta = []
            for _ in range(min(2**level, end-cursor)):
                leaf, accept = random.split(leaf)
                value, momentum = energy(cursor, mass@((z[cursor]-z[edge])/h), h)
                change = base-value
                if not np.isfinite(change):
                    raise ValueError("Nonfinite proposal weight")
                values.append(change)
                if not momenta or choose(accept, expit(change-weight)):
                    candidate = cursor
                weight = np.logaddexp(weight, change)
                momenta.append(momentum)
                edge, cursor = cursor, cursor+1
            if not momenta:
                raise ValueError("Empty expansion")
            blocked = turned(momenta)
            if choose(merge, 0. if blocked else np.exp(min(0., weight-total))):
                retained = candidate
            total = np.logaddexp(total, weight)
            if forward:
                right = edge
            else:
                left = edge
            if cursor == end:
                break
            if blocked:
                raise ValueError("Expanded a turning subtree")
        if cursor != end or not np.array_equal(points[retained], event["theta"]):
            raise ValueError("Changed retained proposal")
        rate = float(np.mean(np.exp(np.minimum(0., values))))
        if i < plan["warmup"]:
            step *= 10.*np.exp((rate-plan["target_accept"])/(.05*11.))
        discrepancy = max(abs(step-event["step_size"]), abs(rate-event["acceptance"]))
        if not discrepancy <= 1.e-8:
            raise ValueError("Changed adaptation or acceptance")
        checks.append(dict(retained=retained, moving=current != retained, excluded_subtree=bool(blocked),
                           choices=len(values), maximum_error=discrepancy))
        current = retained
    if cursor != len(points) or min(margins) <= 1.e-8:
        raise ValueError("Unmatched positions or ambiguous uniform comparison")
    return dict(checks=checks, minimum_margin=float(min(margins)), draws=len(margins))
