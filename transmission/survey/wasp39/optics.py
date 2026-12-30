"""Secondary G395H calibration choices. Keep the atmospheric prior unchanged."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from likelihood import training
from measure import radius
from photo import optics, RV
from run import WORK, digest

CASES = {"rvBlue":dict(rv=RV-30.),"rvStar":dict(rv=-58.4421),"rvZero":dict(rv=0.),
         "narrowLSF":dict(scale=.85),"wideLSF":dict(scale=1.15),"flatLight":dict(flat=True)}


def build():
    assert jax.default_backend()=="gpu"
    out = Path(os.environ["W39_JOB"])
    grid = json.loads((WORK/"gridG3/grid.json").read_text())
    t = training()
    info = {}
    for name, kw in CASES.items():
        nu, op, err = optics(grid,t,**kw)
        p = out/f"{name}.npz"
        np.savez(p,start=op.start,weight=op.weights)
        info[name] = dict(sha256=digest(p),L1=err,grid=len(nu),settings=kw)
    (out/"variants.json").write_text(json.dumps(info,indent=2))


def operators():
    root = WORK/"wavelength1"
    info = json.loads((root/"variants.json").read_text())
    for name in CASES:
        p = root/f"{name}.npz"
        assert digest(p)==info[name]["sha256"]
        with np.load(p) as f:
            yield jnp.asarray(f["start"]),jnp.asarray(f["weight"])


def with_variants(high):
    def evaluate(p,data,extra):
        depth = high(p,data)
        def project(start,weight):
            i = start[:,None]+jnp.arange(weight.shape[1])
            return radius(jnp.sqrt(jnp.sum(depth[i]*weight,axis=1)*1.e-6))
        return jnp.stack([project(*op) for op in (data[-2:],*extra)])
    return jax.jit(evaluate)


if __name__ == "__main__":
    build()
