"""Independent dense-metric replay of finite, nondivergent NUTS trajectories.

The NumPy calculation uses the stored physical predictions and responses.
JAX supplies only the original keys, momenta and direction choices.
"""

from jax import random
import numpy as np
from scipy.special import expit


def check(plan, index, run, bank, *, likelihood=None):
    """Optionally supply the physical log likelihood and its total score."""
    lo, hi, sigma, y, metric = (np.asarray(plan[k]) for k in
                              ("lower", "upper", "sigma", "observed", "inverse_mass"))
    initial, *transitions, complete = run["events"]
    count, depth = len(run["visited"]), plan["max_depth"]
    expected = ["warmup"]*plan["warmup"] + ["draw"]*plan["draws"]
    if (run["status"] != "complete" or initial["event"] != "initial"
            or [r["event"] for r in transitions] != expected or complete["event"] != "complete"
            or complete["evaluations"] != count or sum(complete["counts"].values()) != count
            or complete["counts"]["ACCEPTED"] != count):
        raise ValueError("Incomplete physical trajectory")
    key, _, initial_key = random.split(random.PRNGKey(plan["seeds"][index]), 3)
    factor = np.linalg.cholesky(np.linalg.inv(metric))
    points = np.asarray(run["visited"])

    def close(x, y, tol=2.e-10):
        d = float(np.max(abs(np.asarray(x)-y)))
        if not d <= tol:
            raise ValueError(f"Mismatch in independent physical replay ({d:.4g})")
        return d

    def momentum(rng):
        return factor @ np.asarray(random.normal(rng, lo.shape))

    def kinetic(r):
        return .5*r@metric@r

    def turn(momenta):
        l, r = momenta[0], momenta[-1]
        total = np.sum(momenta, axis=0) - .5*(l+r)
        return min(l@metric@total, r@metric@total) <= 0.

    def potential(i):
        theta = points[i]
        f, jac = bank[tuple(theta)]
        u = (theta-lo)/(hi-lo)
        if likelihood is None:
            residual = (np.asarray(f)-y)/sigma
            logp = -.5*np.sum(residual**2+np.log(2*np.pi*sigma**2))
            score = -np.asarray(jac).T@(residual/sigma)
        else:
            logp, score = likelihood(theta, f, jac)
        value = -logp - np.sum(np.log(u)+np.log1p(-u))
        gradient = -(hi-lo)*u*(1-u)*score + 2*u-1
        return value, gradient

    def logit(theta):
        return np.log(theta-lo)-np.log(hi-theta)

    close(points[0], initial["theta"])
    close(points[0], plan["starts"][index])
    value, _ = potential(0)
    close(value, initial["potential"], 1.e-8)
    close(value+kinetic(momentum(initial_key)), initial["energy"], 1.e-8)
    current, cursor, step, summaries = 0, 1, plan["step_size"], []
    for event in transitions:
        key, noise, branch = random.split(key, 3)
        start = (logit(points[current]), momentum(noise), current)
        base = potential(current)[0] + kinetic(start[1])
        states, energies, directions = [start], {current: base}, []
        worst, reverse = 0., 0.
        for level in range(depth):
            branch, flip, _ = random.split(branch, 3)
            direction = 1 if random.bernoulli(flip) else -1
            directions.append(direction)
            h = direction*step
            z, r, last = edge = states[-1] if direction > 0 else states[0]
            subtree, stop = [], False
            for n in range(1, 2**level+1):
                r = r - .5*h*potential(last)[1]
                z = z + h*(metric@r)
                if cursor >= count:
                    raise ValueError("Missing physical leaf")
                worst = max(worst, close(lo+(hi-lo)*expit(z), points[cursor]))
                value, grad = potential(cursor)
                r = r - .5*h*grad
                subtree.append((z, r, cursor))
                energies[cursor] = value + kinetic(r)
                last, cursor = cursor, cursor+1
                # Each completed dyadic subtree is checked before doubling again.
                stop = any(turn([s[1] for s in subtree[-m:]]) for m in
                           (2**k for k in range(1, level+1)) if n % m == 0)
                if stop:
                    break
            states = states+subtree if direction > 0 else subtree[::-1]+states
            # Reverse each expansion using the same measured gradients.
            reverse_path = [edge, *subtree]
            for k in range(len(subtree), 0, -1):
                r = r + .5*h*potential(reverse_path[k][2])[1]
                z = z - h*(metric@r)
                r = r + .5*h*potential(reverse_path[k-1][2])[1]
            reverse = max(reverse, close(np.r_[z, r], np.r_[edge[0], edge[1]]))
            stop = stop or turn([s[1] for s in states])
            if stop:
                break
        steps = len(states)-1
        if event["diverging"] or event["steps"] != steps or event["evaluations"] != cursor:
            raise ValueError("Divergence or changed termination")
        retained = next((k for k in energies if np.array_equal(points[k], event["theta"])), None)
        if retained is None:
            raise ValueError("Retained position absent from this tree")
        close(energies[retained], event["energy"], 1.e-8)
        close(potential(retained)[0], event["potential"], 1.e-8)
        delta = np.asarray(list(energies.values())[1:])-base
        close(np.mean(np.exp(np.minimum(0., -delta))), event["acceptance"], 1.e-8)
        summaries.append(dict(phase=event["event"], steps=steps, step_size=step, directions=directions,
                              retained=retained, moved=bool(retained != current), turned=bool(stop),
                              depth_limited=not bool(stop), maximum_position_error=worst,
                              reverse_error=reverse, maximum_energy_error=float(np.max(abs(delta))),
                              acceptance=event["acceptance"]))
        current, step = retained, event["step_size"]
    if cursor != count:
        raise ValueError("Unused physical leaves")
    return summaries
