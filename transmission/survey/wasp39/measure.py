"""Use an affine radius coordinate for NIRSpec and NIRISS, ppm for LRS."""
from pathlib import Path

import numpy as np

DATA = Path("../wasp39b/data")
R0 = .145
SCALE = 2.e6 * R0
BASE = 1.e6 * R0**2
GASES = ("H2O", "CO2", "CO", "CH4", "SO2", "H2S")
CASES = ("G", "GS", "GSM")


def radius(r):
    return SCALE * (r - R0)


def bins(wave, sigma, det, res=300, phase=0.):
    """Form detector-specific inverse-variance means without filling gaps."""
    keys = []
    for d in np.unique(det):
        w = wave[det == d]
        k = np.arange(len(w)) // 10 if res == 0 else np.floor(res*np.log(w/w[0]) + phase)
        keys.extend(zip(np.full(len(w), d), k))
    assert np.all(np.diff(det) >= 0) and len(det) == len(sigma) == len(wave)
    _, j = np.unique(keys, axis=0, return_inverse=True)
    raw = (j == np.arange(j.max()+1)[:, None]) / sigma**2
    return j, raw / raw.sum(1, keepdims=True)
