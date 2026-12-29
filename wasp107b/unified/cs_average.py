"""Two prior-preserving evaluations of the specified CS2 decline."""
import json
import os
from pathlib import Path
import sys
import time

import jax.numpy as jnp
import numpy as np

from marginal import Atmosphere, G_VIEWS, likelihood, TEMPS
from odds_table import U, read
from solve import contamination
from strata import pattern

def run(src,knee="30"):
    fit,shift = {"30":("uLevelProfiles",.46),"300":("uCSKnee",1.2)}[knee]
    profile = "CS2-deep-4-"+knee
    shifts = [0.,shift]
    start = time.monotonic()
    dest = Path(os.environ["MCEG_RESULT"])
    ref = read(src,"reference")
    assert ref["model"]=="weak" and read(ref["source"],"stats")["done"]
    ix = [ref["labels"].index(v+"/joint") for v in G_VIEWS]
    with np.load(U/src/"draws.npz") as f:
        p,original,expected = f["p"],f["y"],f["ll"][:,ix]
    assert np.all((-12.<=p[:,22])&(p[:,22]<=-3.))
    np.testing.assert_allclose(p[:,6],np.log10(3.e-8))
    a = Atmosphere(limit=1,model="weak")
    mask = jnp.asarray(pattern(a.engine.pressure,profile))
    np.testing.assert_allclose(mask[:7],a.profile)
    evaluate = likelihood(96,instrument="co")
    y = np.empty((len(shifts),*original.shape))
    ll = np.empty((len(shifts),*expected.shape))
    log_cs = -12.+np.mod(p[None,:,22]+12.+np.array(shifts)[:,None],9.)
    np.testing.assert_allclose(log_cs[0],p[:,22],atol=1.e-12)
    assert np.all((-12.<=log_cs)&(log_cs<=-3.))
    for t in TEMPS:
        ids = np.flatnonzero(p[:,1]==t)
        if not len(ids):
            continue
        tables,lines,mass = a.load(t)
        def model(q,x):
            trace = lines,10.**x*mask[7:],mass
            return a.engine.model(q[:15],mask[:7],tables,trace)
        i = ids[0]
        np.testing.assert_allclose(a(p[i]),original[i],atol=1.e-6,rtol=0.)
        np.testing.assert_allclose(evaluate(original[i])[:4],expected[i],atol=1.e-6,rtol=0.)
        if t==510:
            k = "noiseThree-full"+profile+"_510"
            q = np.array(read(fit,"scores")[k]["p"])
            gold = np.load(U/fit/"fits.npz")[k+"_y"]
            np.testing.assert_allclose(model(q,q[22])*contamination(q,3400),gold,atol=1.e-5,rtol=0.)
        for i in ids:
            for j in range(len(shifts)):
                v = model(p[i],log_cs[j,i])
                ll[j,i] = evaluate(v)[:4]
                y[j,i] = v
        del tables,lines,mass
        print(src,t,len(ids),round(time.monotonic()-start,1),flush=True)
    assert set(p[:,1]).issubset(TEMPS) and 510 in p[:,1]
    assert np.isfinite(y).all() and np.isfinite(ll).all()
    np.savez(dest.with_name("decline.npz"),y=y,ll=ll,log_cs=log_cs)
    dest.with_name("control.json").write_text(json.dumps(dict(source=src,profile=profile,shifts=shifts)))
    dest.write_text(json.dumps(dict(summary="Reference ExoJAX on the existing uniform CS2 quadrature, twice with the same prior on deep CS2. No new draws.")))


if __name__=="__main__":
    run(*sys.argv[1:])
