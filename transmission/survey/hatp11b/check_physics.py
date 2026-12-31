"""Geometric limits and independent gas, transit and photometric checks."""
from pathlib import Path
import numpy as np
import jax.numpy as jnp
import yaml
from exojax.utils.constants import m_u, opacity_factor
from atmosphere import START, deck, solver, illuminate, R_sun, GM_jup, RSTAR, MP
from system import limb, ECC, OMEGA
from photometry import basis, transit
from response import grid_info
from trial import OUT, digest, save


def main():
    catalog = next(Path("work/planetlib001/.venv/lib").glob("python*/site-packages/planetlib/catalog"))
    refs = {}
    for name in ["radiation/spherical_transmission", "atmosphere/columns"]:
        path = catalog / (name+".yaml")
        meta = yaml.safe_load(path.read_text())["model"]
        assert meta["id"] == "planetlib."+name.replace("/", ".")
        assert meta["implementation"]["revision"] == "definition:1"
        refs[meta["id"]+".model@1"] = digest(path)
    factor = float(opacity_factor*m_u)
    assert abs(factor/1.e6-1.) < 1.e-6
    anomaly = np.deg2rad(90.-OMEGA)
    e = 2.*np.arctan(np.sqrt((1.-ECC)/(1.+ECC))*np.tan(anomaly/2.))
    phase = float(1.-(e-ECC*np.sin(e))/(2.*np.pi))
    assert abs(phase-.87421) < .0001
    t = np.linspace(-4800., 4800., 301)
    u = limb([.9, 3., 9.])
    m = basis(t, 3400., 0., 1., u)
    b = np.stack([transit(t, 3400., 0., 1., a, b) for a,b in u.T], axis=1)
    basis_err = float(np.max(abs(m-b)))
    assert basis_err < 1.e-6
    grid = grid_info("linesG1")
    grid["temps"] = [500, 1350]
    nu = np.geomspace(1860., 3700., 128)
    forward = solver(grid, nu)[0]
    x = jnp.zeros((2, 40, len(nu)), dtype="f4")
    zero = ((x,)*6, jnp.zeros(len(nu)), jnp.zeros((2, len(nu))))
    p = START.copy()
    p[2] = 0.
    d = float(1.e6*p[0]**2)
    transparent = float(np.max(abs(forward(p, zero)-d)))
    assert transparent < .001
    rng = np.random.default_rng(11452)
    lines = tuple(jnp.asarray(10.**rng.uniform(-27., -18., x.shape), dtype="f4") for _ in range(6))
    data = (lines, jnp.full(len(nu), 1.e-29), jnp.full((2, len(nu)), 1.e-46))
    high, exo = forward(p, data, True)
    reference = float(np.max(abs(high-exo)))
    fast = float(np.max(abs(high-forward(p, data))))
    assert reference < .02 and fast < .02, (reference, fast)
    # The opaque disk should vary continuously with the log cloud pressure.
    vals = []
    for pc in [0., -1., -2.249999, -2.25, -2.250001, -6., -8.]:
        p[2] = pc
        vals.append(float(forward(p, zero)[0]))
    assert np.all(np.diff(vals) > 0.) and vals[4]-vals[2] < .01
    geom = deck(jnp.full(40, .001), jnp.arange(39, -1, -1)*.001+1., -5.5, jnp.float64)
    assert abs(geom[-1]-1.022**2) < 1.e-10
    # A two-pixel disk with different spot-to-quiet ratios cannot be averaged in depth.
    q = np.array([[d, d], [0., 0.], [0., 0.]])
    ratio = np.zeros((3,5,2))
    ratio[0] = [.4, .9]
    pred = illuminate(q, ratio, 1000., .2, np)
    np.testing.assert_allclose(pred[0], d/(.8+.2*ratio[0,0]), atol=1.e-9)
    np.testing.assert_allclose(illuminate(q, ratio, 1000., 0., np), q)
    results = dict(references=refs, cgs_per_bar=factor, periastron_phase=phase, radius_cm=RSTAR*R_sun.cgs.value,
                   planet_gm_cgs=MP*GM_jup.cgs.value, basis_error_ppm=basis_err,
                   transparent_ppm=transparent, vs_art_ppm=reference, fast_ppm=fast, deck_ppm=vals)
    print(results)
    save(OUT / "physics.json", results)


if __name__ == "__main__":
    main()
