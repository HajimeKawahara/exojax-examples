"""Check the joint optima with direct ExoJAX spectra and a deeper pressure boundary."""
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from detector import sample
from exact import compare, SPECIES
from expand import teacher_for
from forecast import ROOT, read
from grid import geometry, wavenumber_grid
from joint import Joint, LIMITS, optics, released
from observations import inputs


def calculate(g,data,states,pc,nx,nl):
    n = len(g["wave"])+sum(len(v[1]) for v in data.values())
    result = {k:np.full(n,np.nan) for k in states}
    for band,limits in LIMITS.items():
        nu = wavenumber_grid(*limits,nx,xsmode="premodit")[0]
        op = optics(nu,band,g,data)
        if not op:
            continue
        art = geometry(nu,nl,top=1.e-10,bottom=10.)
        spec = compare(nu,art,SPECIES,states,pc,None,True,isotope=True,
                       opacity=None if band=="mid" else teacher_for(band))
        for key,y in spec.items():
            for i,a,b in op:
                result[key][i] = sample(a,b,jnp.asarray(y))
        del spec
        print("Finished",band,nx,nl,flush=True)
    assert np.isfinite(list(result.values())).all()
    return result


def run(job,case,models,grids,previous=None):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    g,data = inputs(),released()
    obs = Joint(g,np.load(ROOT/"score/released.npy"),data,case)
    d = read(job+"/fits.npz")
    pc = float(read("isoMeans/fits.npz")["cloud_bar"])
    states = {k:d[case+"_"+k+"_best"] for k in models.split(",")}
    prior = {k:d[case+"_"+k+"_"+str(int(p[1]))+"_y"] for k,p in states.items()}
    reference = prior
    if previous:
        saved = read(previous+"/direct.npz")
        grid = list(json.loads((ROOT/previous/"changes.json").read_text()))[-1]
        prior = {k:saved[grid+"_"+k] for k in states}
        assert all(y.shape==reference[k].shape for k,y in prior.items())
    def norms(y):
        return {k:float(np.linalg.norm(v)) for k,v in obs.parts(y)}
    rows,values = {},{}
    for grid in grids.split(","):
        nx,nl = map(int,grid.split("x"))
        current = calculate(g,data,states,pc,nx,nl)
        rows[grid] = {}
        for k,y in current.items():
            step = y-prior[k]
            change = y-reference[k]
            delta = change-current["uniform"]+reference["uniform"]
            rows[grid][k] = dict(previous=norms(step),total=norms(change),contrast=norms(delta),
                                 chi=obs.costs(y),original=obs.costs(reference[k]))
            values[grid+"_"+k] = y
        prior = current
        np.savez(dest.with_name("direct.npz"),**values)
        dest.with_name("changes.json").write_text(json.dumps(rows,indent=2))
    dest.write_text(json.dumps(dict(summary="Numerical changes in fitted joint predictions. Compare absolute fit, differences and grid convergence.",
        metrics={k:dict(value=np.linalg.norm(list(v["previous"].values())),unit="noise norm")
                 for k,v in rows[grid].items()})))


if __name__=="__main__":
    run(*sys.argv[1:])
