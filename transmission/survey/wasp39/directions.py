"""Test physical injections and local degeneracies on binned GS fit points only."""
import os
from pathlib import Path

import jax
import numpy as np
from scipy.special import ndtr, ndtri
from exojax.utils.information import orthramp

from detail import Detail
from forecast import ALPHA
from likelihood import training
from model import GASES, HIGH, LOW, load_band
from optics import CASES, operators, with_variants
from run import WORK
from score import table


def projected(delta, jac):
    """The conditional vectors and nuisance columns already lie in the range of Q."""
    length = np.linalg.norm(jac,axis=0)
    active = length>1.e-5
    x = jac[:,active]/length[active]
    result = orthramp(delta,x,delta[:,None],np.ones(len(delta)))
    q = float(result["q"][0])
    ref = delta - x@np.linalg.lstsq(x,delta,rcond=1.e-11)[0]
    np.testing.assert_allclose(q,ref@ref,atol=1.e-8,rtol=1.e-7)
    return ref


def run():
    out = Path(os.environ["W39_JOB"])
    d = Detail(training())
    forward, high, data = load_band("G","optG2")
    model = jax.jit(forward,static_argnums=2)
    alt, ops = with_variants(high), tuple(operators())
    def y(p):
        return np.asarray(model(p,data,True))

    def jac(p):
        cols = []
        for k,step in enumerate([10.,2.,.02,.02]+[.02]*6):
            if np.isfinite(p[k]):
                a,b = p.copy(),p.copy()
                a[k],b[k] = max(LOW[k],p[k]-step),min(HIGH[k],p[k]+step)
                cols.append(d(y(b)-y(a)))
        spectra = dict(zip(("base",*CASES),np.asarray(alt(p,data,ops))))
        np.testing.assert_allclose(spectra["base"],y(p),atol=.002,rtol=0.)
        for a,b in (("rvBlue","rvStar"),("narrowLSF","wideLSF"),("base","flatLight")):
            cols.append(d(spectra[b]-spectra[a]))
        return np.stack(cols,axis=1)

    best = np.load(WORK/"fits1/all_GS.npz")["p"]
    full = y(best)
    results, store = [], {}
    for key,gas in enumerate(GASES[:5],4):
        p = np.load(WORK/"fits1"/f"{gas}_GS.npz")["p"]
        null = y(p)
        delta = d(full-null)
        ref = projected(delta,jac(p))
        store[gas] = np.stack([null,delta,ref])
        results.append((gas,"refit",np.linalg.norm(delta),np.linalg.norm(ref),
                        ndtr(np.linalg.norm(ref)+ndtri(ALPHA))))
        q = best.copy()
        q[key] = -np.inf
        base = y(q)
        design = jac(q)
        for level in {"H2O":[-4,-3,-2],"CO2":[-5,-4,-3],"CO":[-4,-3,-2],
                      "CH4":[-7,-6,-5,-4],"SO2":[-7,-6,-5,-4]}[gas]:
            q[key] = level
            v = d(y(q)-base)
            signal = np.linalg.norm(projected(v,design))
            results.append((gas,level,np.linalg.norm(v),signal,ndtr(signal+ndtri(ALPHA))))
        print(gas,results[-1],flush=True)
    np.savez(out/"vectors.npz",**store)
    table(out,"injections.csv","gas log_vmr fixed_profile_distance projected_distance local_power",results)


if __name__ == "__main__":
    run()
