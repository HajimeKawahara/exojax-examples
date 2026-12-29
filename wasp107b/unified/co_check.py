"""Verify CO profiles, stellar integration and reuse of the preceding likelihoods."""
import json
import os
from pathlib import Path

import numpy as np

from co_predict import likelihoods, read, selected, U
from marginal import Atmosphere, DEPTH, GRADIENT, G_VIEWS, direct, free, likelihood, prior
from solve import contamination


def run():
    out = Path(os.environ["MCEG_RESULT"])
    table = read("uCarbonPredG384","g395h")["rows"]
    rng = np.random.default_rng(59334)
    errors = {}
    fits = []
    for tag in GRADIENT:
        engine = Atmosphere(limit=1,model=tag)
        assert free(tag)==free("weak")
        for u in rng.random((32,len(free(tag)))):
            np.testing.assert_array_equal(prior(u,tag),prior(u,"weak"))
        with np.load(U/"uCarbonHold/fits.npz")as a:
            rows = [k for k in table if "CO-"+tag+"-4-30@ppb30" in k]
            assert len(rows)==5
            for k in rows:
                p = np.array(table[k]["p"])
                assert p[6]==np.log10(3.e-8)
                y = a[k.split("/")[1]+"_y"]/contamination(p,3400)
                fits.append((k,y))
                errors[k] = abs(y-np.asarray(engine(p))).max()
        engine.load.cache_clear()
    print("ppm",max(errors.values()),flush=True)
    assert max(errors.values())<.0001
    y = np.stack([r for k,r in fits])
    dense = likelihoods(y,96)
    checks = {}
    for svd in (False,True):
        fn = likelihood(96,svd=svd,instrument="co")
        ll = np.stack([fn(r) for r in y])
        checks["svd" if svd else "dense"] = abs(ll-dense).max()
    other = likelihood(96,svd=True,instrument=True)
    checks["earlier"] = abs(np.stack([other(r)[::3] for r in y])-dense[:,:4]).max()
    control = np.stack([direct(r,96,["Three-full","Three-dropG395H"]) for r in y])
    checks["direct"] = abs(control-dense[:,[0,4]]).max()
    high = likelihoods(y,384)
    for i,key in enumerate(G_VIEWS):
        v = selected("Three-"+key).obs["G395H"]
        score = high[:,i]-high[:,-1]-.5*(v.logdet+len(v.data)*np.log(2.*np.pi))
        true = [table[k]["all" if key=="full" else key] for k,_ in fits]
        checks[key] = abs(score-true).max()
    print(checks,flush=True)
    assert max(checks.values())<1.e-6
    refs = dict.fromkeys(GRADIENT,read("uGradGuide","integrals")["base"])
    out.with_name("quadrature.json").write_text(json.dumps(dict(
        labels=DEPTH,references=refs,checks=checks,ppm=errors),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Verified opposite CO gradients against ten four-visit fits and their G395H point forecasts.")))


if __name__=="__main__":
    run()
