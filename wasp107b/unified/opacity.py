"""Cache unmodified ExoJAX PreMODIT matrices for repeated fits on a fixed grid."""
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import jax
import jax.numpy as jnp
import numpy as np

from catalogs import LIMITS
from grid import geometry, snapshot, teacher, OpaPremodit, wavenumber_grid
from spectroscopy import MINOR, line_model
from exact import SPECIES
from trial import digest

U = Path("work/unified")
BOUNDS = {"mid":(1860.,3700.), "short":LIMITS["short"], "long":(650.,2230.)}
GASES = SPECIES + MINOR
TEMPS = "365,410,450,480,510,545,580,630,700,790"


def staged(job, name):
    book = json.loads((U/job/"snapshots.json").read_text())
    folder = Path(book["folder"])
    assert folder.parent==Path("/dev/shm") and folder.name.startswith("wasp107-u-")
    path = folder/(name+".npz")
    assert digest(path)==book["files"][name]["sha256"]
    return path


def line_source(band, gas, nu, trace=None, width=None):
    if trace:
        path = staged(trace, "all"+gas)
    elif band == "mid":
        if width is None:
            return (line_model if gas in MINOR else teacher)(gas,nu)
        assert gas in SPECIES
        path = None
    else:
        key = "CO2" if gas=="CO2def" else gas
        if key in ("NH3","H2S",*MINOR[2:]) or (key=="SO2" and band=="short"):
            path = staged("uAux2",band+key)
        else:
            path = staged("u"+band.capitalize(),key)
    line = snapshot(gas,nu[0],nu[-1],path)
    if not len(line.lines.nu_lines):
        return None
    if width is not None:
        from dataclasses import replace
        assert float(width) in (.5,1.,2.)
        key = "alpha_ref" if line.meta.dbtype=="exomol" else "gamma_air"
        line = replace(line,**{key:getattr(line,key)*float(width)})
    return OpaPremodit.from_snapshot(line,nu,auto_trange=(300.,1000.),diffmode=1,
             broadening_resolution=dict(mode="single",value=None),profile_kernel="real_space")


def run(band, temps=TEMPS, nx="1048576", nl="48", slope="0", trace="", species="", storage="float64", width=None):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    scratch = Path("work/scratch") if os.getenv("WASP107_DISK")=="1" else Path("/dev/shm")
    scratch.mkdir(mode=0o700,exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=scratch,prefix="wasp107-u-xs-"+band+"-"))
    print("scratch",folder,flush=True)
    n, layers, alpha = int(nx), int(nl), float(slope)
    grid = list(map(float,temps.split(",")))
    gases = species.split(",") if species else GASES
    nu, _, res = wavenumber_grid(*BOUNDS[band],n,xsmode="premodit")
    art = geometry(nu,layers)
    art.change_temperature_range(300.,1000.)
    profiles = [art.powerlaw_temperature(t*1000.**alpha,alpha) if alpha
                else jnp.full_like(art.pressure,t) for t in grid]
    records = {}
    start = time.monotonic()
    def save(g,t,x):
        assert np.isfinite(x).all()
        path = folder/f"{g}-{t:g}.npy"
        assert storage in ("float64","float32")
        np.save(path,np.asarray(x,dtype=storage))
        if storage=="float32":
            assert np.array_equal(np.load(path,mmap_mode="r"),np.asarray(x,dtype=np.float32))
        return digest(path)
    with ThreadPoolExecutor(max_workers=3) as io:
        for gas in gases:
            opa = line_source(band,gas,nu,trace,width)
            if opa is None:
                assert trace
                records[gas] = None
                print(band,gas,"no lines",flush=True)
                continue
            writes = [io.submit(save,gas,t,np.array(opa.xsmatrix(p,art.pressure))) for t,p in zip(grid,profiles)]
            records[gas] = dict(mass=float(opa.molmass),sha256=[w.result() for w in writes])
            print(band,gas,"grid",round(time.monotonic()-start,1),flush=True)
            del opa
            gc.collect()
    book = dict(folder=str(folder),band=band,nx=n,nl=layers,R=float(res),slope=alpha,
                limits=BOUNDS[band],temps=grid,files=records)
    if width is not None:
        book["width"] = float(width)
    if storage=="float32":
        book["storage"] = storage
    out.with_name("grid.json").write_text(json.dumps(book,indent=1))
    out.write_text(json.dumps(dict(summary="Direct CUDA ExoJAX cross sections cached for "+band+".",
            metrics=dict(R=dict(value=float(res),unit="1"),layers=dict(value=layers,unit="count"),
                         temperatures=dict(value=len(grid),unit="count")))))


if __name__=="__main__":
    run(*sys.argv[1:])
