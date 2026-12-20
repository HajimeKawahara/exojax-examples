"""Replay the conditional C122 likelihood ratios from the published spectra."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from likelihood import log_likelihood


STUDY = Path(__file__).resolve().parents[2] / "mceg/studies/wasp18b"
PROFILE = STUDY / "profile"


def test_profile_likelihood(isolated_test_environment):
    settings = json.loads((STUDY / "continued_turn.json").read_bytes())["settings"]
    observed = np.array(settings["observed"])
    sigma = np.array(settings["sigma"])
    with (PROFILE / "points.csv").open(newline="") as stream:
        points = list(csv.DictReader(stream))
    spectra = np.genfromtxt(PROFILE / "spectra.csv", delimiter=",", names=True)
    names = [row["fit"] for row in points]
    assert len(set(names)) == len(points) == 14
    assert spectra.dtype.names == ("wavelength_um", *names)
    assert np.all(np.diff(spectra["wavelength_um"]) > 0)
    assert len(spectra) == len(observed) == len(sigma) == 121 and np.all(sigma > 0)

    # The saturated fit has zero residual. Subtraction cancels the normalizing terms.
    predicted = np.stack([spectra[name] for name in names])
    saturated = log_likelihood(observed, observed, sigma)
    scores = 2 * np.asarray(saturated - log_likelihood(predicted, observed, sigma))
    delta = scores - scores.min()
    for key, values in [("chi2", scores), ("delta_chi2", delta)]:
        expected = [float(row[key]) for row in points]
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-9)

    best, previous, *limits = points
    assert best["fit"] == "best" and delta[0] == 0
    assert previous["fit"] == "co_020" and float(previous["carbon_oxygen"]) == 0.20
    assert 0 < delta[1] < 1
    assert np.max(np.abs(predicted[0] - predicted[1]) / sigma) < 0.125
    assert all(0 <= float(p["max_scaled_score"]) < 0.001 for p in points)
    assert all(float(p["min_scaled_eigenvalue"]) > 0 for p in points)

    outer = chi2.ppf(0.95, 1)
    columns = {"metal": "metal_scale", "co": "carbon_oxygen", "irradiation": "irradiation"}
    for parameter, column in columns.items():
        rows = [p for p in limits if p["parameter"] == parameter]
        low68, high68, low95, high95 = rows
        assert [p["side"] for p in rows] == ["low", "high", "low", "high"]
        values = [float(p[column]) for p in (low95, low68, best, high68, high95)]
        assert np.all(np.diff(values) > 0)
        for point, target in zip(rows, [1, 1, outer, outer], strict=True):
            assert abs(float(point["target_delta_chi2"]) - target) < 1e-12
            change = float(point["delta_chi2"])
            if parameter == "co" and point == low95:
                assert point["kind"] == "search_floor" and values[0] == 0.001
                assert 1 < change < outer
            else:
                assert point["kind"] == "crossing" and abs(change - target) <= 0.002
