"""Request one exact grid or run the pinned survey line generator on new nodes."""
import os
import sys
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np

from wasp39 import opacities as lines
from opacity_store import DEFAULT, Store, fingerprint, request, validate, check_array
from trial import OUT, digest, read, save


def build(band, power, layers, spacing):
    gases = list(lines.GASES)
    temps = list(range(500, 1351, spacing))
    if temps[-1] != 1350 or jax.default_backend() != "gpu" or not jax.config.x64_enabled:
        raise ValueError("Use CUDA, x64 and the full temperature prior")
    spec = dict(exojax="21ad0c5f49fc3eae40acc3c5cab39f9a1b3b0aec",
                generator=digest(lines.__file__), snapshot_reader=digest("../../wasp107b/gpu/grid.py"),
                gases=gases, solver="OpaPremodit", diffmode=1, profile_kernel="real_space",
                auto_trange=[500, 1500], dtype="<f4", jax=version("jax"), backend="cuda",
                jax_enable_x64=True, hapi=version("hitran-api"))
    bounds = lines.BOUNDS[band]
    nu, _, resolution = lines.wavenumber_grid(*bounds, 2**power, xsmode="premodit")
    atmosphere = lines.geometry(nu, layers, top=1e-10)
    meta = dict(band=band, size=len(nu), layers=layers, temps=temps, R=float(resolution),
                pressure=np.asarray(atmosphere.pressure).tolist(), bounds=list(bounds),
                broad="single", masses=[], snapshots={})
    for gas in gases:
        for name, _ in lines.components(gas):
            path = lines.INPUT / f"{band}_{name}.npz"
            meta["snapshots"][name] = digest(path)
            if name == gas:
                with np.load(path) as f:
                    meta["masses"].append(float(f["molmass"]))
    req = request(spec, meta)
    save(OUT / "request.json", req)
    key = fingerprint(req)
    store = Store(DEFAULT)
    dest = OUT / "lines"
    if (store.grids / (key + ".json")).exists():
        recipe, grid = store.read(key)
        if request(recipe, grid) != req:
            raise ValueError("Unexpected store entry")
        store.stage(key, dest)
    else:
        dest.mkdir()
        os.environ["W39_JOB"] = str(dest)
        lines.build(band, power, layers, ",".join(map(str, temps)))
        grid = read(dest / "grid.json")
        validate(spec, grid)
        if request(spec, grid) != req:
            raise ValueError("Generated configuration differs from request")
        for name, pin in grid["files"].items():
            check_array(dest / name, grid)
            if digest(dest / name) != pin:
                raise ValueError(name)
        save(dest / "opacity.json", dict(key=key, recipe=spec, mode="new",
                                        grid_sha256=digest(dest / "grid.json")))
    print(band, key, read(dest / "opacity.json")["mode"])


if __name__ == "__main__":
    build(sys.argv[1], *map(int, sys.argv[2:]))
