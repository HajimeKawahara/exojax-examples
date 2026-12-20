"""Compare the imported MCEG equations with WASP-18b calculations and spectra."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mceg.schema_v06")
sp = pytest.importorskip("sympy")
from mceg import load_contract, to_sympy

from tools.rce.thermal import energy


ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "mceg/studies/wasp18b/profile"


@pytest.fixture(scope="module")
def equations():
    contract = load_contract(ROOT / "mceg/contracts/wasp18b_components.yaml")
    return {item.id.rsplit(".", 1)[-1]: to_sympy(item.sympy) for item in contract.equations}


def test_pixel_flux_ratio(equations, isolated_test_environment):
    pytest.importorskip("astropy")
    from examples._rce_observation import pixel_flux_ratio

    weights = np.array([[1., 1., 0.], [0., 0.5, 1.]])
    planet = np.array([9., 8., 7.])
    star = np.array([1., 2., 3.])
    area = float(equations["area_ratio"].rhs.subs("R", 0.1))
    pixels = {"w": lambda k: weights[:, k - 1],
              "Fp": lambda k: planet[k - 1], "Fs": lambda k: star[k - 1]}
    ratio = sp.lambdify(sp.symbols("A n"), equations["binned_ratio"].rhs, [pixels, "numpy"])
    np.testing.assert_allclose(ratio(area, len(star)), pixel_flux_ratio(weights, planet, star, 0.01),
                               rtol=1e-14)


def test_binned_thermal_contributions(equations):
    spectra = np.genfromtxt(PROFILE / "spectra.csv", delimiter=",", names=True)
    sources = np.genfromtxt(PROFILE / "emission.csv", delimiter=",", names=True)
    layers = np.loadtxt(PROFILE / "contribution.csv", delimiter=",", skiprows=1)
    top, base, cells = layers[:, 0], layers[:, 1], layers[:, 2:]
    atmospheric = sp.lambdify(sp.Symbol("N"), equations["atmospheric_sum"].rhs,
                              [{"d": lambda i: cells[i - 1]}, "numpy"])
    thermal = atmospheric(len(cells))
    absorbers = [name for name in sources.dtype.names if name not in ("wavelength_um", "bottom", "reflected")]
    np.testing.assert_allclose(thermal, sum(sources[key] for key in absorbers), rtol=2e-12)
    budget = sp.lambdify(sp.symbols("B H L"), equations["total_ratio"].rhs, "numpy")
    np.testing.assert_allclose(budget(sources["bottom"], thermal, sources["reflected"]),
                               spectra["best"], rtol=2e-12)

    args = (sp.Function("d")(sp.Symbol("i")), *sp.symbols("H P_top P_base"))
    density = sp.lambdify(args, equations["pressure_density"].rhs, "numpy")
    per_dex = density(cells, thermal, top[:, None], base[:, None])
    np.testing.assert_allclose(np.log10(base / top) @ per_dex, 1., rtol=2e-12)
    peak = np.sqrt(top * base)[per_dex.mean(axis=1).argmax()]
    assert round(1000 * peak) == 43


def test_fixed_group_entropy_rates(equations):
    temperature = np.array([1200., 1800., 2300., 3000.])
    mass = np.array([2., 4., 5.])
    flux = np.array([4., 7., 1., 9.])
    rates, _ = energy(temperature, mass, np.array([0, 0, 1]), flux)

    # A mixed pair and a single radiative cell. The bottom carries no mass.
    for rate, start, stop in zip(rates, (0, 2), (2, 3), strict=True):
        cells = {"m": lambda i: mass[start + i - 1], "T": lambda i: temperature[start + i - 1]}
        weight = sp.lambdify(sp.Symbol("N"), equations["mass_temperature"].rhs, [cells, "numpy"])
        capacity = equations["entropy_capacity"].rhs.subs("W", weight(stop - start))
        heating = equations["heating"].rhs.subs({"F_base": flux[stop], "F_top": flux[start]})
        expected = equations["rate"].rhs.subs({"Q": heating, "G": capacity})
        np.testing.assert_allclose(float(expected), rate, rtol=1e-14)
