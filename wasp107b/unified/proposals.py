"""OrthRAMP screen of direct atmospheric changes. All columns use the same channels."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np
from orthramp import factorize, evaluate_amplitude

from grains import components
from model import GASES, START, SCALE
from passbands import U
from planet import Planet, manifest
from retrieval import factors
from search import observation
from silica import silica
from solve import Hypothesis, STEP


class Materials(Planet):
    @lru_cache
    def grains(self,candidates):
        if candidates[0][0]!="SiO2":
            return super().grains(candidates)
        assert len(candidates)==1
        pdb = silica(U/"uSilica")
        pdb.load_miegrid()
        r = candidates[0][1]*1.e-4
        return tuple((components(art,pdb,r),) for art in self.arts)


def proposals(engine,tables,t,p,star):
    for gas in manifest("uMidBlend","grid")["files"]:
        fn = Hypothesis(star=star,trace=gas).forward(engine,tables,t)
        for v in (-8,-6,-4,-3):
            q = p.copy()
            q[22] = v
            yield f"trace:{gas}:{v}",fn(q)
    baseline = Hypothesis(star=star)
    for k,gas in enumerate(GASES):
        for pressure in (1.e-5,1.e-4,1.e-3):
            f = factors(engine.pressure,gas,"step",pressure)
            for side in ("deep","upper"):
                if side=="upper":
                    f[k] = 1.01-f[k]
                fn = baseline.forward(engine,tables,t,jnp.asarray(f))
                yield f"{side}:{gas}:{pressure}",fn(p)
    for grain in ("MgSiO3","Mg2SiO4","Fe","Al2O3","SiO2"):
        for i,r in enumerate(np.logspace(-1.5,0.,4)):
            fn = Hypothesis(star=star,grain=grain,radius=r).forward(engine,tables,t)
            for v in (-9,-7,-5,-3):
                q = p.copy()
                q[20] = v
                yield f"grain:{grain}:{i}:{v}",fn(q)
    for v in (.4,1.,2.,4.):
        q = p.copy()
        q[13] = v
        yield f"settling:haze:{v}",baseline.forward(engine,tables,t)(q)


def assess(obs,solution,engine,tables,t,star):
    p = np.asarray(solution["p"])
    model = Hypothesis(star=star).forward(engine,tables,t)
    y = model(p)
    def residual(q):
        return np.r_[obs.residual(model(q)), (q[10:12]-START[10:12])/SCALE[10:12]]
    z = residual(p)
    np.testing.assert_allclose(z@z,solution["cost"],atol=1.e-5)
    h = np.diag(STEP*2.e-4)
    # Fixed temperature and local tangent, including the active nuisance axes.
    jac = np.column_stack([(residual(p+h[j])-residual(p-h[j]))/.0004 for j in solution["free"]])
    op = factorize(jac,noise_std=np.ones(len(z)))
    names,pred = zip(*proposals(engine,tables,t,p,star))
    diff = np.column_stack([np.r_[obs.white(obs.observe(m-y)),0.,0.] for m in pred])
    r,g = np.asarray(op.apply(z)),np.asarray(op.apply(diff))
    q = np.sum(g*g,axis=0)
    score = r@g
    a = evaluate_amplitude(score,q,fixed=1.,lower=0.,upper=1.)
    amp = np.asarray(a["a_bounded"])
    gains = (2*r[:,None]-g*amp)*g*amp
    np.testing.assert_allclose(gains.sum(0),a["gain_bounded"],atol=2.e-6)
    group = {**obs.rows,"prior":np.arange(len(z)-2,len(z))}
    return {k:dict(gain=float(a["gain_bounded"][i]),fraction=amp[i],
                     fixed=float(a["gain_fixed"][i]),norm2=q[i],
                     parts={v:gains[ix,i].sum() for v,ix in group.items()})
            for i,k in enumerate(names)}


def main(items="poly,poly3400,native3400",temps="450,510,580"):
    dest = Path(os.environ["MCEG_RESULT"])
    engine = Materials()
    results = {}
    for t in map(int,temps.split(",")):
        tables = engine.load(t)
        for name in items.split(","):
            view = "native" if name.startswith("native") else "poly"
            star = int(name[len(view):] or "0")
            job = "uStars" if star else "uBase"
            key = f"{name}_{t}"
            state = json.loads((U/job/"scores.json").read_text())[key]
            r = assess(observation(view),state,engine,tables,t,star)
            results[key] = r
            dest.with_name("ranking.json").write_text(json.dumps(results,allow_nan=False))
            print(key,sorted([(round(v["gain"],2),s) for s,v in r.items()],reverse=True)[:6],flush=True)
        del tables
    dest.write_text(json.dumps(dict(summary="Linear screen of finite changes before nonlinear refits. Stellar treatment and temperature fixed in each group.")))


if __name__=="__main__":
    main(*sys.argv[1:])
