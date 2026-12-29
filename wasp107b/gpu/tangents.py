"""Physical responses at the frozen compressed reference, independent of test depths."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np

from grid import ROOT, GASES
from model import load, SCALE
from observations import inputs, total, Observation
from retrieval import forward, jacobian, index, factors


def run(source):
    dst = Path(os.environ["MCEG_RESULT"])
    ref = dict(np.load(ROOT/source/"fits.npz"))
    g = inputs()
    obs = Observation(np.zeros(len(g["wave"])),total(g),g["wave"])
    if source.startswith("iso"):
        from isotopes import load_iso
        art,_,_,predict = load_iso()
    else:
        art,_,_,predict = load()
    engine = jax.jit(predict)
    outputs = {}
    for name in ("uniform","COstep","CH4power","CH4step","COsector","CH4sector","color","steep"):
        if name+"_p" not in ref:
            continue
        f = ref[name+"_f"]
        p = ref[name+"_p"]
        free = ref[name+"_free"]
        other = ref.get(name+"_other")
        fn = forward(engine,f,other)
        np.testing.assert_allclose(fn(p),ref[name+"_y"],rtol=0.,atol=1.e-5)
        if other is not None:
            # Limiting asymmetry if the rich third lies entirely on one limb.
            outputs[name+"_asymmetry"] = (2./3.)*np.asarray(engine(p,f)-engine(p,other))
        if source.startswith("iso") and name!="uniform":
            continue
        j = jacobian(fn,p,free)
        outputs[name+"_jac"] = j
        if name!="uniform":
            continue
        check = jacobian(fn,p,free,delta=1.e-4)
        err = np.linalg.norm(obs.white(check-j)*SCALE[free],axis=0)
        print("Whitened derivative discrepancy",err,flush=True)
        outputs["derivative_error"] = err
        for gas in GASES:
            off = factors(np.asarray(art.pressure),gas,"off")
            outputs["omit_"+gas] = fn(p)-np.asarray(engine(p,off))
        z = np.log10(art.pressure)
        edges = np.arange(-9.,1.)
        outputs["edges"] = edges
        for gas in GASES[:5]:
            response = []
            for lo,hi in zip(edges[:-1],edges[1:]):
                layer = (z>=lo)&(z<hi)
                h = np.zeros_like(f)
                h[index(gas),layer] = 1.e-3
                r = (np.asarray(engine(p,10.**h))-np.asarray(engine(p,10.**-h)))/.002
                response.append(r)
            outputs[gas+"_layer"] = np.array(response).T
            errsum = np.linalg.norm(obs.white(np.sum(response,0)-j[:,3+index(gas)]))
            print(gas,"layer sum error",errsum,flush=True)
            assert errsum<.003
    np.savez(dst.with_name("jacobian.npz"),**outputs)
    dst.write_text(json.dumps(dict(summary="Conditional forecasts and pressure responses ready for projection.",
                                   metrics=dict(max_change=dict(value=float(err.max()),unit="noise norm")))))


if __name__=="__main__":
    run(sys.argv[1])
