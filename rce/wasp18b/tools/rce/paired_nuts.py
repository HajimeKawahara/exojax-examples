"""Replay two coexisting physical solutions with externally specified prior odds."""

from marginal import marginalize
from physical_nuts import NeedEvaluation as NeedEvaluation, _trajectory


def trajectory(evaluate, log_odds, observed, sigma, lower, upper, initial, **settings):
    """Request the pair at an exact position or stop immediately.

    The provider verifies common physics, branch membership and derivative
    certificates before returning spectra (2, bins) and total Jacobians
    (2, bins, parameters). The log odds of the second branch relative to
    the first must be a differentiable scalar function of theta.
    """
    if not callable(log_odds):
        raise ValueError("Require explicit branch odds")

    def combine(theta, likelihoods, ok):
        a, b = likelihoods
        return marginalize((a, ok), (b, ok), log_odds(theta))

    return _trajectory(evaluate, observed, sigma, lower, upper, initial, settings, combine_pair=combine)
