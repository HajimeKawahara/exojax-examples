"""One extra spectral doubling for the SOSS falsification forecasts."""
import json
import os
from pathlib import Path

import jax
import numpy as np
from exact import compare, SPECIES
from expand import teacher_for
from forecast import read
from grid import geometry, wavenumber_grid
from hitran import ranges
from other import sample


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    means = read("isoMeans/fits.npz")
    states = {k:means[k+"_p"] for k in ("uniform","COcap")}
    states["full_uniform"] = read("isoNative/fits.npz")["uniform_p"]
    for kind in ("Means","Native"):
        states["sulfur"+kind] = read("chem"+kind+"/chemistry.npz")["sulfurColor_p"]
    nu = wavenumber_grid(*ranges["short"],4194304,xsmode="premodit")[0]
    art = geometry(nu,264,top=1.e-10,bottom=10.)
    y = compare(nu,art,SPECIES,states,float(means["cloud_bar"]),None,True,
                isotope=True,opacity=teacher_for("short"))
    d = sample("short",nu,y,False)
    np.savez(out.with_name("predictions.npz"),**d)
    out.write_text(json.dumps(dict(summary="Refined short wavelength spectra for grid sensitivity. No new observations.")))


if __name__=="__main__":
    run()
