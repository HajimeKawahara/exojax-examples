"""Three short P7 NUTS runs at the original noisy synthetic injection."""

import numpy as np

from physical_nuts import NeedEvaluation, trajectory
from recovery import design


def experiment(point, lower, upper, prediction, response, sigma):
    """Set the inverse mass once from the nominal response in logit coordinates."""
    point, lower, upper, prediction, response, sigma = map(
        np.asarray, (point, lower, upper, prediction, response, sigma))
    if (point.shape != (3,) or lower.shape != point.shape or upper.shape != point.shape
            or not np.all(np.isfinite(upper-lower) & (lower < point) & (point < upper))
            or sigma.ndim != 1 or sigma.shape != prediction.shape or sigma.size == 0
            or not np.all(np.isfinite(prediction) & np.isfinite(sigma) & (sigma > 0.))
            or response.shape != (len(sigma), 3) or not np.isfinite(response).all()):
        raise ValueError("Invalid P7 calibration")
    scale = (point-lower)*(upper-point)/(upper-lower)
    weighted = response*scale/sigma[:, None]
    # The transformed uniform contributes 2*u*(1-u) to the Hessian.
    prior = 2.*scale/(upper-lower)
    metric = np.linalg.inv(weighted.T@weighted + np.diag(prior))
    observation = prediction + np.random.default_rng(20261014).normal(size=sigma.size)*sigma
    return dict(lower=lower.tolist(), upper=upper.tolist(), observed=observation.tolist(), sigma=sigma.tolist(),
                starts=design(point, lower, upper).tolist(), inverse_mass=metric.tolist(),
                warmup=1, draws=2, step_size=.04, max_depth=4, target_accept=.85, seeds=[20261215, 20261216, 20261217])


def advance(settings, bank, index):
    """Run until the next exact request, using only certified pairs in bank."""
    def fetch(theta):
        key = tuple(theta)
        if key not in bank:
            raise NeedEvaluation(theta)
        return bank[key]

    args = {k: settings[k] for k in ("lower", "upper", "observed", "sigma", "warmup", "draws",
                                      "step_size", "max_depth", "target_accept", "inverse_mass")}
    return trajectory(fetch, initial=settings["starts"][index], seed=settings["seeds"][index], **args)
