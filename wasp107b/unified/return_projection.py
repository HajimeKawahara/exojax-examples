"""Project reference atmospheres on the existing G395H response grid in batches."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from detector import response, sample
from response_power import Sulfur, TEMPS, VARIANTS, arrays, band, pressure_profile, layout, read, U
from return_domain import limits_for


@jax.jit
def convolve(y,ops):
    return jnp.stack([sample(start,k,y) for start,k in ops])


def run(nominal,alternate,*jobs):
    start = time.monotonic()
    out = Path(os.environ["MCEG_RESULT"])
    g = arrays()[0]
    use = g["use"]
    ix = layout()[0]["G395H"]
    engine = Sulfur()
    guard = jobs[-1].endswith("GuardRepeat")
    model = read(jobs[0],"reference")["model"] if guard else ""
    if guard:
        expected = ("weak","weakBare") if model in ("weak","weakBare") else (model,)
        assert all(read(s,"reference")["model"] in expected for s in jobs[:-1])
    profile = pressure_profile(engine,model if model in ("deep","upper") else "")
    nu = np.asarray(engine.arts[0].nu_grid)
    ops = [tuple(map(jnp.asarray,response(nu,g,variant=tag))) for tag in VARIANTS]
    h = np.load(U/"uReturn/filter.npz")["weights"]
    pair = guard or jobs[-1] in ("pair","line")
    control = jobs[-1] if guard else "uLineRepeat" if jobs[-1]=="line" else "uRepeatPair"
    if pair:
        jobs = jobs[:-1]
        with np.load(U/control/"filter.npz") as f:
            np.testing.assert_array_equal(f["wave"],g["wave"][use])
            other = -f["weights"]
    names = read(nominal,"manifest")["selected"]
    with np.load(U/alternate/"forecasts.npz") as f:
        ratios = [f[k] for k in VARIANTS]
        chosen = np.stack([f[k+"_selected"] for k in VARIANTS],axis=1)
    pars,quiet,output,lookup = [],[],{},{}
    for src in jobs:
        with np.load(U/src/"draws.npz") as a:
            lookup[src] = sum(map(len,pars))
            pars.append(a["p"])
            quiet.append(a["y"][:,ix])
    p = np.vstack(pars)
    p[:,20:22] = -30.,0.
    y = np.vstack(quiet)
    ids = {lookup[k]+int(i):m for m,(k,i) in enumerate(s.split("/") for s in names)}
    limits = np.full((len(p),len(ops),3),np.nan)
    if pair:
        second = np.full_like(limits,np.nan)
    err = np.zeros(2)

    def save(rows,models):
        err[0] = max(err[0],np.max(abs(models[:,0]-y[rows])))
        for i,j in enumerate(rows):
            if j in ids:
                err[1] = max(err[1],np.max(abs(models[i]-chosen[ids[j]])))
        assert err.max()<1.e-5
        for i,r in enumerate(ratios):
            limits[rows,i] = limits_for(h,models[:,i],r,use)
            if pair:
                second[rows,i] = limits_for(other,models[:,i],r,use)

    pending = None
    with ThreadPoolExecutor(1) as pool:
        for t in TEMPS:
            select = np.flatnonzero(p[:,1]==t)
            if not len(select):
                continue
            lines,mass = engine.traces(t,["CS2"])
            spectrum = band(engine,0,p[select[0]],lines,mass,profile)
            for i in range(0,len(select),32):
                rows = select[i:i+32]
                models = np.stack([np.asarray(convolve(spectrum(np.ones(8),p[j]),ops)) for j in rows])
                if pending:
                    pending.result()
                pending = pool.submit(save,rows,models)
                if i%1024==0:
                    print(t,i,len(select),round(time.monotonic()-start,2),flush=True)
            del spectrum,lines,mass
        pending.result()
    assert np.isfinite(limits).all()
    with np.load(U/nominal/"bounds.npz") as f:
        for src,j in lookup.items():
            group = limits[j:j+len(f[src])]
            np.testing.assert_allclose(group[:,0],f[src],atol=1.e-6,rtol=0.)
            if pair:
                # For each filter a larger score favors a repeat.
                output[src] = -np.stack([group,second[j:j+len(group)]]).swapaxes(1,2)
                with np.load(U/control/"bounds.npz") as base:
                    np.testing.assert_allclose(output[src][1,0],base[src],atol=1.e-6,rtol=0.)
                assert np.all(np.diff(output[src],axis=-1)<=1.e-7)
                continue
            for i,tag in enumerate(VARIANTS):
                output[src+"/"+tag] = group[:,i]
    print("errors",err,flush=True)
    np.savez_compressed(out.with_name("joint.npz" if pair else "bounds.npz"),**output)
    out.with_name("check.json").write_text(json.dumps(dict(n=len(p),subset=len(ids),errors=err.tolist())))
    out.write_text(json.dumps(dict(summary="All reference planets and nine responses with frozen filters. Reproduced the nominal spectra, bounds and selected responses.")))


if __name__=="__main__":
    run(*sys.argv[1:])
