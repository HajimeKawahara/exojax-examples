"""Validate a fixed, linear detector operator on fully synthetic spectra."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from exojax.utils.grids import wavenumber_grid

from detector import matrix, response, sample, velocities

dest = Path(os.environ["MCEG_RESULT"])
nu = wavenumber_grid(1860., 3700., int(sys.argv[1]), xsmode="premodit")[0]
g = dict(np.load("work/split/train.npz"))
start, k = response(nu, g)
fine = matrix(nu, g, order=9)
test = 20600. + 1200.*np.sin(nu*3) + 700.*np.cos(nu*1.73)
y = sample(start, k, test)
assert y.device.platform == "gpu" and y.dtype == np.float64
diff = np.max(abs(fine @ test - y))
mean = (k * ((1.e4 / nu)[start[:,None] + np.arange(k.shape[1])])).sum(1)
np.testing.assert_allclose(mean, g["wave"], rtol=0, atol=.0006)
print(jax.devices(), velocities(), "max ppm", diff, "mean shifts", np.percentile(mean-g["wave"], [0,50,100]))
if diff > .05:
    raise ValueError("Refine pixel integration.")
np.savez(dest.with_name("detector.npz"), start=start, weights=k, nu=nu)
dest.write_text(json.dumps(dict(
    summary="PHOENIX-weighted ExoJAX detector response passed synthetic integration checks. Next combine with transmission spectra.",
    metrics={"max_pixel_integration_change": dict(value=float(diff),unit="ppm")})))
