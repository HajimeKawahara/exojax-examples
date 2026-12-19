"""Independent NumPy audit for the study's one-direction NUTS tree."""

from jax import random
import numpy as np
from scipy.special import expit


def check(positions, predictions, jacobians, sigma, lower, upper, settings, events, pending=None):
    """Replay every kick and drift from measured spectra and return to the start."""
    theta, spectra, response, sigma, lower, upper = map(
        np.asarray, (positions, predictions, jacobians, sigma, lower, upper))
    count, ndim = theta.shape
    depth = settings["max_depth"]
    metric = np.asarray(settings["inverse_mass"])
    if (settings["warmup"] or settings["draws"] != 1 or not 1 <= count <= 2**depth
            or (count == 2**depth) != (pending is None)
            or spectra.shape != (count, sigma.size) or response.shape != (*spectra.shape, ndim)
            or not np.array_equal(metric, np.diag(np.diag(metric)))
            or not np.all((lower < theta) & (theta < upper)) or not np.all(sigma > 0)):
        raise ValueError("Invalid constant-metric tree")
    key, _, initial_key = random.split(random.PRNGKey(settings["seed"]), 3)
    _, momentum, key = random.split(key, 3)
    directions = []
    for _ in range(depth):
        key, turn, _ = random.split(key, 3)
        directions.append(1 if random.bernoulli(turn) else -1)
    if len(set(directions)) != 1:
        raise ValueError("This audit requires one direction throughout the tree")
    h = directions[0]*settings["step_size"]
    inv = np.diag(metric)
    p = np.asarray(random.normal(momentum, (ndim,)))/np.sqrt(inv)
    z = np.log(theta[0]-lower)-np.log(upper-theta[0])
    origin = np.r_[z, p]

    def kinetic(mom):
        return .5 * (mom*inv)@mom

    def close(x, y, tol=2.e-12):
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.max(abs(np.asarray(x)-y)) > tol:
            raise ValueError("Inconsistent velocity Verlet trajectory")

    gradients, energies, potentials = [], [], []
    worst = 0.
    for i in range(count):
        u = expit(z)
        projected = lower + (upper-lower)*u
        close(projected, theta[i])
        worst = max(worst, float(np.max(abs(projected-theta[i]))))
        residual = (spectra[i]-spectra[0])/sigma
        value = .5*np.sum(residual**2+np.log(2*np.pi*sigma**2))-np.sum(np.log(u)+np.log1p(-u))
        grad = ((upper-lower)*u*(1.-u))*(response[i].T@(residual/sigma)) + 2.*u-1.
        gradients.append(grad)
        if i:
            p = p - .5*h*grad
        energies.append(value+kinetic(p))
        potentials.append(value)
        if i+1 < count:
            p = p - .5*h*grad
            z = z + h*inv*p

    close(potentials[0], events[0]["potential"], 1.e-9)
    init = np.asarray(random.normal(initial_key, (ndim,)))/np.sqrt(inv)
    close(potentials[0]+kinetic(init), events[0]["energy"], 1.e-9)
    delta = np.asarray(energies) - energies[0]
    retained = None
    if pending is not None:
        next_z = z + h*inv*(p-.5*h*gradients[-1])
        close(lower + (upper-lower)*expit(next_z), np.asarray(pending))
    else:
        _, draw, done = events
        if (draw["steps"] != count-1 or done["evaluations"] != count or draw["diverging"]
                or sum(done["counts"].values()) != count or done["counts"]["ACCEPTED"] != count):
            raise ValueError("Incomplete or divergent tree")
        retained = int(np.argmin(np.linalg.norm(theta-draw["theta"], axis=1)))
        close(theta[retained], np.asarray(draw["theta"]))
        close(energies[retained], draw["energy"], 1.e-9)
        close(potentials[retained], draw["potential"], 1.e-9)
        close(np.mean(np.exp(np.minimum(-delta[1:], 0.))), draw["acceptance"], 1.e-9)

    for j in range(count-1, 0, -1):
        p = p + .5*h*gradients[j]
        z = z - h*inv*p
        p = p + .5*h*gradients[j-1]
    close(np.r_[z, p], origin)
    return dict(directions=directions, retained=retained, maximum_position_error=worst,
                reverse_error=float(np.max(abs(np.r_[z, p]-origin))), energy_errors=delta.tolist())
