"""Sensitivity to the measured LSF, stellar illumination, wavelength zero point and missing pixels."""
import json
import os
from pathlib import Path

import jax
import numpy as np
from scipy.ndimage import median_filter
from detector import matrix
from forecast import read
from observations import inputs


def gaps(g):
    rows = []
    for det in (False,True):
        sel = g["d"]==det
        col = g["col"][sel]
        missing = np.setdiff1d(np.arange(min(col),max(col)),col)
        loc = np.interp(missing,col,g["wave"][sel])
        mask = (loc>=4.5)&(loc<=5.) if det else (loc>=3.28)&(loc<=3.36)
        k = missing[mask]
        err = median_filter(np.sqrt(g["cov"].diagonal()[sel]),size=35)
        rows.append(np.stack([np.full(len(k),det),k,np.interp(k,col,err),
                              *[np.interp(k,col,g[name][sel]) for name in ("wave","lo","hi")]]))
    return dict(zip(("d","col","sigma","wave","lo","hi"),np.column_stack(rows)))


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dst = Path(os.environ["MCEG_RESULT"])
    high = read("fineIso/spectra.npz")
    nu = high.pop("nu")
    reference = read("fineIso/depths.npz")
    spectra = np.column_stack(list(high.values()))
    g = inputs()
    variants = ("base","cool","hot","plus","minus","wide","narrow","quarter",
                "full","outside","red","blue","static")
    values = dict(names=list(high),variants=variants)
    for name in (*variants,"smooth"):
        values[name] = matrix(nu,g,variant=name)@spectra
        if name=="base":
            np.testing.assert_allclose(values[name],np.column_stack([reference[k] for k in high]),
                                       rtol=0.,atol=1.e-6)
        print(name,"change",np.max(abs(values[name]-values["base"])),flush=True)
    missing = gaps(g)
    values["missing"] = matrix(nu,g,public=(missing["wave"],missing["hi"]-missing["lo"]))@spectra
    values.update({"missing_"+key:value for key,value in missing.items()})
    row = np.flatnonzero((missing["col"]==676)&(missing["d"]==0))
    gas = list(high)
    v = values["missing"][row.item()]
    norm = abs(v[gas.index("CH4step")]-v[gas.index("CH4step_without_CH4")])/missing["sigma"][row.item()]
    np.savez(dst.with_name("calibration.npz"),**values)
    dst.write_text(json.dumps(dict(summary="Recomputed responses and hypothetical gap contributions. Keep missing columns out of all tests.",
                          metrics=dict(gap676=dict(value=float(norm),unit="SNR")))))


if __name__=="__main__":
    run()
