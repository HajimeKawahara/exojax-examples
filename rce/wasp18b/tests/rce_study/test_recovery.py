"""The physical provider must see every missing least-squares request."""

import numpy as np
import pytest

import recovery


def test_pending_recovery_resumes_all_starts_and_preserves_failures():
    lower, upper, truth = -np.ones(3), np.ones(3), np.zeros(3)
    sigma = np.full(3, .05)
    args = (truth, lower, upper, truth, sigma)
    cache = {}

    def lookup(p):
        if tuple(p) not in cache:
            raise recovery.Pending
        return cache[tuple(p)]

    def diagnostic(j, x, *unused):
        np.testing.assert_allclose(j, np.eye(3)*20)
        return {"truth_within_3sigma": bool(np.max(abs(x)) < .15)}

    for i in range(20):
        pending, results = recovery.fits(*args, lookup, diagnostic)
        if i == 0:
            np.testing.assert_array_equal(pending, recovery.design(truth, lower, upper))
        if not pending:
            break
        for p in pending:
            assert tuple(p) not in cache
            cache[tuple(p)] = p, np.eye(3)
    assert not pending and all(r["passed"] and len(r["runs"]) == 3 for r in results)
    np.testing.assert_allclose(results[1]["observed"], np.random.default_rng(20261014).normal(size=3)*sigma)
    first = next(iter(cache))
    cache[first] = np.zeros(3), np.full((3, 3), np.nan)
    pending, results = recovery.fits(*args, lookup, diagnostic)
    assert not pending
    for r in results:
        assert not r["passed"] and r["runs"][0]["status"] == "failed"
    with pytest.raises(ValueError, match="design"):
        recovery.fits(*args[:-1], -sigma, lookup, diagnostic)
