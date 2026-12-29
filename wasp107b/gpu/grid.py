"""Build ExoJAX Diffgrid opacity archives on a common transmission grid."""
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from exojax.database.contracts import Lines, MDBMeta, MDBSnapshot
from exojax.opacity import OpaDiffgrid, OpaPremodit, saveopa
from exojax.rt import ArtTransPure
from exojax.utils.grids import wavenumber_grid

ROOT = Path("work/gpu")
TEMPERATURES = np.array([300., 355., 420., 490., 565., 660., 775., 900., 1000.])
GASES = ("H2O", "CO2", "CO", "CH4", "SO2", "NH3", "H2S")


def geometry(nu, nl, top=1.e-9, bottom=1.):
    return ArtTransPure.from_pressure_boundaries(top, bottom, nl, nu_grid=nu)


def snapshot(name, low, high, path=None):
    with np.load(path or ROOT / ("db" + name) / "mdb.npz") as f:
        meta = MDBMeta(str(f["dbtype"]), float(f["molmass"]), f["T_gQT"], f["gQT"])
        nu = f["nu_lines"]
        use = (nu > low) & (nu < high)
        lines = Lines(nu[use], f["elower"][use], f["line_strength_ref_original"][use])
        keys = ("alpha_ref", "n_Texp") if meta.dbtype == "exomol" else ("isotope", "gamma_air", "n_air")
        extra = {k: f[k][use] for k in keys}
        if "uniqiso" in f:
            extra["uniqiso"] = f["uniqiso"]
    return MDBSnapshot(meta, lines, **extra)


def teacher(name, nu, broad="single", mode=1):
    snap = snapshot(name, nu[0], nu[-1])
    option = dict(mode=broad, value=None if broad == "single" else 0.3)
    return OpaPremodit.from_snapshot(snap, nu, auto_trange=(300., 1000.),
                                    broadening_resolution=option, diffmode=mode,
                                    profile_kernel="real_space")


def build(name, nx, nl, broad, mode):
    start = time.monotonic()
    if jax.default_backend() != "gpu" or not jax.config.x64_enabled:
        raise RuntimeError("Require CUDA in double precision.")
    dest = Path(os.environ["MCEG_RESULT"])
    nu, _, res = wavenumber_grid(1860., 3700., nx, xsmode="premodit")
    art = geometry(nu, nl)
    opa = teacher(name, nu, broad, mode)
    print(name, "grid", res, opa.lbd_coeff.shape, time.monotonic()-start, flush=True)
    table = OpaDiffgrid(opa, TEMPERATURES, art.pressure)
    table.check_pressure_grid(art.pressure)
    t = jnp.full(nl, 613.)
    xs = table.xsmatrix(t)
    check = opa.xsmatrix(t, art.pressure)
    if not bool(jnp.all(jnp.isfinite(xs))) or not bool(jnp.all(jnp.isfinite(check))):
        raise ValueError("Nonfinite cross sections.")
    errors = jnp.sum(abs(xs-check),axis=1)/jnp.sum(abs(check),axis=1)
    audit = dict(gas=name, nx=nx, layers=nl, R=float(res), broadening=broad, diffmode=mode,
                 dE=float(opa.dE), Tref=float(opa.Tref), Twt=float(opa.Twt),
                 max_relative_L1=float(errors.max()), min=float(check.min()), max=float(check.max()))
    print(audit, "seconds", time.monotonic()-start, flush=True)
    saveopa(table, str(dest.with_name("opa.npz")), format="npz", extra_meta=audit)
    dest.write_text(json.dumps(dict(
        summary=f"ExoJAX {name} grid ready. Check convergence in transmission before scoring.",
        metrics=dict(R=dict(value=float(res),unit="1"), max_relative_L1=dict(value=float(errors.max()),unit="1"),
                     elapsed=dict(value=time.monotonic()-start,unit="s")))))


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
