"""Cache isothermal ExoJAX line opacities on fixed pressure and frequency grids."""
import gc
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from hapi import abundance

from wasp107b.gpu.grid import geometry, snapshot, OpaPremodit, wavenumber_grid
from run import WORK, digest

INPUT = WORK/"inputs"
BOUNDS = {"G": (1860., 3700.), "S": (3300., 12099.), "M": (700., 2229.)}
GASES = ("H2O", "CO2", "CO", "CH4", "SO2", "H2S")


def components(gas):
    # ExoMol strengths are per isotopologue. HITRAN already includes abundance.
    if gas == "CO":
        return [(key, abundance(5, i)) for i, key in enumerate(("CO", "13CO", "C18O"), 1)]
    if gas == "CO2":
        return [("CO2", abundance(2, 1)), ("CO22", 1.), ("CO23", 1.), ("CO24", 1.)]
    return [(gas, 1.)]


def build(band, logsize, layers, temperatures, broad="single", reuse=None):
    assert jax.default_backend() == "gpu" and jax.config.x64_enabled
    dest = Path(os.environ["W39_JOB"])
    size, nl = 2**int(logsize), int(layers)
    temps = json.loads("["+temperatures+"]")
    assert np.all(np.diff(temps)>0)
    nu, _, res = wavenumber_grid(*BOUNDS[band], size, xsmode="premodit")
    art = geometry(nu, nl, top=1e-10)
    grid = dict(band=band, size=size, layers=nl, temps=temps, R=float(res),
                pressure=np.asarray(art.pressure).tolist(), bounds=list(BOUNDS[band]),
                broad=broad, masses=[], files={}, snapshots={})
    if reuse:
        old = json.loads((WORK/reuse/"grid.json").read_text())
        assert set(old["temps"])<=set(temps)
        for key in ("band","size","layers","R","pressure","bounds","broad"):
            assert old[key]==grid[key], key
        temps = [t for t in temps if t not in old["temps"]]
    start = time.monotonic()
    for gas in GASES:
        sums = np.zeros((len(temps), nl, size))
        for key, weight in components(gas):
            path = INPUT/f"{band}_{key}.npz"
            line = snapshot(key, *BOUNDS[band], path)
            print(band, key, len(line.lines.nu_lines), weight, flush=True)
            if key == gas:
                grid["masses"].append(float(line.meta.molmass))
            grid["snapshots"][key] = digest(path)
            opa = OpaPremodit.from_snapshot(
                line, nu, auto_trange=(500., 1500.), diffmode=1,
                broadening_resolution=dict(mode=broad, value=None if broad == "single" else 0.3),
                profile_kernel="real_space")
            for i, t in enumerate(temps):
                temp = jnp.full_like(art.pressure, t)
                xs = np.asarray(opa.xsmatrix(temp, art.pressure))
                if not np.isfinite(xs).all() or xs.max() <= 0.:
                    raise ValueError((key, t))
                sums[i] += weight * np.abs(xs)
            del opa, line, xs
            gc.collect()
        for t, value in zip(temps, sums):
            path = dest/f"{gas}-{t}.npy"
            np.save(path, value.astype(np.float32))
            grid["files"][path.name] = digest(path)
        del sums
        print(band, gas, "saved", round(time.monotonic() - start, 1), flush=True)
    if reuse:
        # Retain existing nodes by hard link only for an otherwise identical grid.
        assert old["masses"]==grid["masses"] and old["snapshots"]==grid["snapshots"]
        for name,pin in old["files"].items():
            source = WORK/reuse/name
            assert digest(source)==pin
            (dest/name).hardlink_to(source)
            grid["files"][name] = pin
    (dest/"grid.json").write_text(json.dumps(grid, indent=2))


if __name__ == "__main__":
    build(*sys.argv[1:])
