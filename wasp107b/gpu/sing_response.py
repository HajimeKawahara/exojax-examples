"""Transport the same atmospheric states through the calibrated G395H variants."""
import gc
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np

from detector import matrix
from exact import compare, SPECIES
from forecast import read
from grid import geometry, wavenumber_grid
from observations import inputs, total, Observation


def run(source, layers):
    assert layers in (132,264) and jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g, states = inputs(), read(source+"/states.npz")
    # Guarantee a methane-free counterfactual for every atmosphere in the design.
    states.update({k+"_without_CH4":p for k,p in states.items() if k.endswith("_methane")})
    names = list(states)
    variants = read("calibrated/calibration.npz")["variants"]
    nu = wavenumber_grid(1860.,3700.,2097152*(layers//132),xsmode="premodit")[0]
    art = geometry(nu,layers,top=1.e-10,bottom=10.)
    # These states are vertically uniform. Batch temperatures to bound host memory.
    temperatures = np.unique([p[1] for p in states.values()])
    spectra = np.empty((len(nu),len(names)),order="F")
    for group in np.array_split(temperatures,1 if layers==132 else 4):
        parts = {k:p for k,p in states.items() if p[1] in group}
        high = compare(nu,art,SPECIES,parts,None,None,True,isotope=True)
        for k,y in high.items():
            spectra[:,names.index(k)] = y
        del high
        gc.collect()
    rows = {}
    for v in variants:
        rows[v] = matrix(nu,g,variant=v,order=7 if layers==132 else 9)@spectra
        print(v,np.max(abs(rows[v]-rows["base"])),flush=True)
    obs = Observation(np.zeros(len(g["d"])),total(g,"base"),g["wave"])
    approx = read(source+"/spectra.npz")
    d = obs.white(rows["base"][:,:len(approx)]-np.column_stack([approx[k] for k in names if k in approx]))
    err = np.linalg.norm(d,axis=0)
    assert np.all(np.isfinite(err)) and len(names)==27 and names[:len(approx)]==list(approx)
    np.savez(out.with_name("response.npz"),names=names,variants=variants,**rows)
    out.write_text(json.dumps(dict(summary="Direct PreMODIT spectra with the published and refitted compositions. Compare both refinements before using the contrasts.",
         metrics={k:dict(value=q,unit="noise norm from retrieval grid") for k,q in zip(names,err)})))


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
