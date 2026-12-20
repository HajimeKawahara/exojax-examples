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


def test_emission_and_layer_sums():
    spectra = np.genfromtxt(PROFILE / "spectra.csv", delimiter=",", names=True)
    sources = np.genfromtxt(PROFILE / "emission.csv", delimiter=",", names=True)
    layers = np.loadtxt(PROFILE / "contribution.csv", delimiter=",", skiprows=1)
    pressure = np.loadtxt(PROFILE / "temperatures.csv", delimiter=",", skiprows=1, usecols=0)
    np.testing.assert_array_equal(sources["wavelength_um"], spectra["wavelength_um"])
    assert layers.shape == (122, 2 + len(spectra))
    top, base = layers[:, 0], layers[:, 1]
    np.testing.assert_array_equal(top[1:], base[:-1])
    np.testing.assert_allclose(np.sqrt(top * base), pressure[:-1], rtol=1e-12, atol=0)
    assert base[-1] == pressure[-1] and np.all(base > top)

    # The two decompositions share reflected light and the black bottom.
    cells = layers[:, 2:]
    names = "Hminus H2O CO CO2 TiO SiO Fe Na K CIA_H2_H2 CIA_H2_He".split()
    parts = np.stack([sources[key] for key in names])
    assert np.all(parts >= 0) and np.all(cells >= 0)
    for thermal in (cells.sum(axis=0), parts.sum(axis=0)):
        total = thermal + sources["bottom"] + sources["reflected"]
        np.testing.assert_allclose(total, spectra["best"], rtol=2e-12, atol=0)

    # Normalize each wavelength before averaging on the nonuniform pressure grid.
    per_dex = cells / cells.sum(axis=0) / np.log10(base / top)[:, None]
    peak = pressure[per_dex.mean(axis=1).argmax()]
    assert round(1000 * peak) == 43
