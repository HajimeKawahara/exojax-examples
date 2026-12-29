"""Make a line-list check on the common subgrid of HITEMP and ExoMol MM."""
import json
import os
from pathlib import Path
import time

import jax
import numpy as np

from grid import ROOT, teacher, saveopa

assert jax.default_backend() == "gpu" and jax.config.x64_enabled
dest = Path(os.environ["MCEG_RESULT"])
nu = np.load(ROOT/"responseA/detector.npz")["nu"]
lo,hi = np.searchsorted(nu,[2900.0001,3199.9999])
hi -= (hi-lo)%2
start = time.monotonic()
opa = teacher("MM",nu[lo:hi])
print("MM",lo,hi,opa.lbd_coeff.shape,time.monotonic()-start,flush=True)
saveopa(opa,str(dest.with_name("opa.npz")),format="npz")
dest.write_text(json.dumps(dict(
    summary="PreMODIT MM spectrum range initialized. Compare methane forecasts.",
    metrics=dict(points=dict(value=int(hi-lo),unit="wavenumbers")))))
