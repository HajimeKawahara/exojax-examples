"""Unocculted cool spots in the MIRI contrast, using a longer PHOENIX grid."""
import json
import os
from pathlib import Path

import jax
import numpy as np

from forecast import ROOT,read
from grid import wavenumber_grid
from hitran import ranges
from instruments import project
from transport import continuum,remove
from visits import select


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    d = read("visitArchive/released.npz")
    e,y,s = (d["MIRI_primary_"+k] for k in ("edges","depth","error"))
    h = read("reportedAxes/weights.npz")["MIRI_weights"]
    p = read("regMIRI/predictions.npz")
    q = json.loads((ROOT/"visitArchive/scores.json").read_text())["MIRI"]["primary"]
    a,b = select(p,q["pair"],e)
    st = read("longStar/light.npz")
    nu = wavenumber_grid(*ranges["long"],131072,xsmode="premodit")[0]
    temps = (4000,3400,3000)
    def star(t):
        return st["w"+str(t)],st["f"+str(t)]
    flux = np.column_stack([np.interp(1.e4/nu,*star(t)) for t in (4400,*temps)])
    w = e.mean(0)
    response = np.minimum(160.,40.+24.*(w-5.))
    def ratios(m):
        return project(nu,flux[:,1:]/flux[:,:1],e,response,order=m,illumination=star(4400),smear=False)
    rr = ratios(20)
    np.testing.assert_allclose(rr,ratios(32),rtol=0.,atol=1.e-5)
    results = {}
    for t,r in zip(temps,rr.T):
        for frac in (0.,.025,.05,.10,.2):
            dil = 1./(1.+frac*(r-1.))
            pred = dil[:,None]*a
            v = remove(continuum(w,2)/s[:,None],(y[:,None]-pred)/s[:,None])
            name = f"{t}_{frac}"
            results[name] = dict(combined=max(h@pred),free=max(h@(b*dil[:,None])),
                   contrast_change=max(h@pred)-max(h@a),chi=min(np.sum(v*v,0)))
            print(name,results[name],flush=True)
    np.savez(out.with_name("ratios.npz"),ratio=rr,temp=temps,w=w)
    out.with_name("effects.json").write_text(json.dumps(results,indent=2))
    out.write_text(json.dumps(dict(summary="MIRI spot dilution on the frozen forecast. Immaculate chord and disk fraction up to 20 percent. No additional test.",
             metrics=dict(highest=dict(value=max(v["combined"] for v in results.values()),unit="ppm")))))
