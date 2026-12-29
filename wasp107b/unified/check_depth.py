"""Check the two limits and material balance of the conversion experiment."""
import json
import os
from pathlib import Path

import jax
import numpy as np

from quench import Cooling, U


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    src = Cooling("CH4")
    fits = json.loads((U/"uCh2/scores.json").read_text())
    pressure = np.geomspace(1.e-9,1.,49)
    rows = []
    for key,d in fits.items():
        p = np.array(d["p"])
        x,mu = src.state(*p[23:])
        for amount in (.98,1.):
            p[22] = np.log10(amount)
            src.cs_boundary = None
            same = src.profile(pressure,p)[0]
            q = p.copy()
            q[22] = -30.
            zero = src.profile(pressure,q)[0]
            for edge in (1.e-20,30.e-6,300.e-6,1.e-3,3.e-3,1.e12):
                src.cs_boundary = edge
                mix,(m,_,_) = src.profile(pressure,p)
                n = mix*mu/m
                loss = amount*min(x[3],x[6]/2.)/(1.+(pressure/edge)**2)
                np.testing.assert_allclose(n[3],x[3]-loss,atol=1.e-14)
                np.testing.assert_allclose(n[7],x[7]+loss,atol=1.e-14)
                err = np.max(abs(src.formula@(n-x[:,None])))
                assert err<1.e-12 and np.min(n)>=0.
                if edge in (1.e-20,1.e12):
                    np.testing.assert_allclose(mix,zero if edge<1. else same,atol=1.e-14)
                rows.append((err,abs(n[7]-x[7]-loss).max()))
    assert rows
    e = np.max(rows,axis=0)
    print(len(rows),e,flush=True)
    out.with_name("checks.json").write_text(json.dumps(dict(n=len(rows),atom_error=e[0],cs2_error=e[1])))
    out.write_text(json.dumps(dict(summary="Two conversion limits and per-layer element conservation checked at fitted quench states. No kinetic interpretation.")))


if __name__=="__main__":
    run()
