"""Compare HITEMP and ExoMol MM with identical transmission and instrument operators."""
import gc
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from detector import sample
from forecast import read
from grid import geometry, teacher, OpaDiffgrid
from isotopes import MINOR, partition, TEMPS
from model import atmosphere
from observations import inputs, means, Observation, total
from spectroscopy import line_model, fixed_tables


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    raw = Observation(np.load(out.parent.parent/"score/released.npy"),c,g["wave"],mask=g["use"])
    low = means(g,c)
    det = read("responseA/detector.npz")
    nu = det["nu"]
    a,b = np.searchsorted(nu,[2900.0001,3199.9999])
    b -= (b-a)%2
    start = det["start"]
    valid = (start>=a)&(start+det["weights"].shape[1]<=b)
    grid = geometry(nu,48)
    local = geometry(nu[a:b],48)
    states = {}
    for source in ("isoMeans","isoNative"):
        sol = read(source+"/fits.npz")
        for key in ("uniform","CH4step","CH4sector"):
            states[source+"_"+key] = tuple(sol.get(key+suffix) for suffix in ("_p","_f","_other","_y"))
    temps = {k:jnp.full_like(local.pressure,p[1]) for k,(p,_,_,_) in states.items()}
    mm = teacher("MM",nu[a:b])
    alt = {k:np.asarray(mm.xsmatrix(t,local.pressure)) for k,t in temps.items()}
    del mm
    gc.collect()
    minor = {k:[] for k in states}
    for gas in MINOR:
        tab = OpaDiffgrid(line_model(gas,nu),TEMPS,grid.pressure)
        for k,t in temps.items():
            minor[k].append(np.asarray(tab.xsmatrix(t)[:,a:b]))
        del tab
        gc.collect()
    gases,xs = fixed_tables(grid,states)
    masses = jnp.array([m.molmass for m in gases])
    rt = jax.jit(atmosphere(local,gases))
    observe = jax.jit(lambda y:sample(start[valid]-a,det["weights"][valid],y))
    records,changes = {},{"valid":valid}
    for key,(p,f,other,y) in states.items():
        small = tuple(jnp.asarray(v) for v in minor[key])
        base = [jnp.asarray(v[:,a:b]) for v in xs.pop(key)]
        def depth(fraction,swap):
            opas = base.copy()
            if swap:
                opas[3] = jnp.asarray(alt[key])
            def one(s):
                factor = s.copy()
                factor[3] *= fraction
                main,extra,bulk = partition(p,factor,np.ones(2),masses)
                return np.asarray(observe(rt(p,main,tuple(opas),tuple(zip(small,extra)),bulk)))
            return one(f) if other is None else (one(f)+2.*one(other))/3.
        base_spec = depth(1.,False)
        np.testing.assert_allclose(base_spec,y[valid],rtol=0.,atol=1.e-4)
        results = {}
        for fraction in (0.,.25,.5,1.,2.,4.,8.):
            pair = [depth(fraction,k) for k in (False,True)]
            delta = np.zeros_like(y)
            delta[valid] = pair[1]-pair[0]
            if fraction==1.:
                changes[key] = delta
            # Hold predictions outside the mutual spectral coverage fixed.
            scores = {}
            for label,obs in (("native",raw),("means",low)):
                fits = []
                for calc in pair:
                    trial = y.copy()
                    trial[valid] = calc
                    fits.append(obs.logp(trial)-obs.logp(y))
                scores[label] = dict(hitemp=fits[0],MM=fits[1],
                         distance=np.linalg.norm(obs.white(obs.observe(delta))))
            results[fraction] = scores
        records[key] = results
        print(key,results[1.],flush=True)
    np.savez(out.with_name("changes.npz"),**changes)
    out.with_name("methane.json").write_text(json.dumps(records,indent=2))
    out.write_text(json.dumps(dict(summary="Compared two standard methane lists at six fitted states. Scaled tests use only their shared wavelength interval.",
            metrics={k:dict(value=v[1.]["native"]["distance"],unit="noise norm") for k,v in records.items()})))


if __name__=="__main__":
    run()
