"""Run pre-specified searches against a fitted atmosphere in observation space."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from checks import diagnostic
from grid import ROOT
from observations import inputs, total, means, Observation
from retrieval import Fit
from stress import observation


def run(source, primary, released="means", extra=None,variant="correlated",support="matched"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    data = dict(np.load(ROOT/source/"fits.npz"))
    sol = Fit.read(data,primary)
    y = None if released=="means" else np.load(ROOT/released/"released.npy")
    if source.startswith("iso"):
        c = total(g,variant)
        obs = means(g,c) if y is None else Observation(y,c,g["wave"],mask=g["use"] if support=="matched" else None)
        # Freeze all template shapes from the compressed training data.
        data = dict(np.load(ROOT/"isoMeans"/"fits.npz"))
    else:
        obs = observation(g,y,"base")
    assert np.isclose(np.sum(obs.residual(sol.y)**2),sol.chi,atol=1.e-4,rtol=0.)
    report = assess(g,obs,sol,data,primary,source.startswith("iso"),y is not None,extra)
    report["reference"] = primary
    print("Fit",report["joint"],report["detectors"])
    print("Maximum",report["peak"],report["fwer"])
    dest.with_name("residuals.json").write_text(json.dumps(report,indent=2))
    dest.write_text(json.dumps(dict(
        summary="Residual family and both detectors checked. Follow up departures and nuisance sensitivity.",
        metrics=dict(peak_p=dict(value=report["peak"]["p"],unit="probability"),
                     deviance=dict(value=report["joint"]["value"],unit="chi2")))))


def assess(g,obs,sol,data,primary="uniform",isotopes=True,native=True,extra=None):
    ld = np.round(obs.observe(g["block"]+g["d"]*5)).astype(int)
    cand = {name[:-2]:v-data[primary+"_y"] for name,v in data.items()
            if name.endswith("_y") and name[:-2] != primary and not name.startswith(("start","mix"))}
    if isotopes:
        stress = dict(np.load(ROOT/"stress"/"fits.npz"))
        for name in ("spot","partial","gradient","inversion"):
            cand[name] = stress[name+"_y"]-stress["base_y"]
        cand.update({k:v for k,v in stress.items() if k.endswith("_change")})
        cand.update({k:v for k,v in np.load(ROOT/"blend2"/"deltas.npz").items() if k.startswith("uniform_")})
        cand["step"] = g["d"].astype(float)
    for d in range(2):
        det = g["d"]==d
        cand["slope"+str(d+1)] = det*(g["wave"]-np.mean(g["wave"][det]))
        cand["alternating"+str(d+1)] = det*(-1.)**g["col"]
    if extra not in (None,"none"):
        cand.update(dict(np.load(ROOT/extra/"candidates.npz")))
    return diagnostic(obs,sol,cand,ld,native=native)


if __name__=="__main__":
    run(*sys.argv[1:])
