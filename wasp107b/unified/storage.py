"""Check mixed storage against the original double precision predictions."""
import json
import os
from pathlib import Path
import time

import jax
import numpy as np

from marginal import Atmosphere, TEMPS, LABELS, likelihood, free, prior
from passbands import U
from quadrature import STATES
from solve import contamination


def archive():
    for model,(job,tag) in STATES.items():
        for src in (job,"uLow","uSingStart"):
            rows = json.loads((U/src/"scores.json").read_text())
            with np.load(U/src/"fits.npz") as f:
                for key,r in rows.items():
                    view = key.rsplit("_",1)[0]
                    if view not in [m+tag for m in ("poly","pMeans","pSing")]:
                        continue
                    if not r["status"] or r["optimality"]>20:
                        continue
                    p = np.array(r["p"])
                    assert p[12]==p[13]==0.
                    yield src+"/"+key,p,f[key+"_y"]/contamination(p,3400)


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    start = time.monotonic()
    engine = Atmosphere()
    terms = likelihood(96)
    diff = {}
    for t in TEMPS:
        engine.load(t)
        for key,p,ref in archive():
            if p[1]!=t:
                continue
            y = engine(p)
            assert y.dtype==np.float64
            ll = np.asarray(terms(y))
            change = ll-np.asarray(terms(ref))
            diff[key] = dict(peak=float(np.max(abs(np.asarray(y)-ref))),ll=ll.tolist(),
                             log_change=change.tolist())
        print(t,len(diff),round(time.monotonic()-start,1),flush=True)
    rng = np.random.default_rng(107901)
    times = []
    for model in STATES:
        begin = time.monotonic()
        for u in rng.random((100,len(free(model)))):
            vals = np.asarray(terms(engine(prior(u,model))))
            assert np.isfinite(vals).all()
        times.append(10.*(time.monotonic()-begin))
        print(model,"ms",round(times[-1],2),flush=True)
    peak = max(v["peak"] for v in diff.values())
    err = max(max(abs(np.array(v["log_change"]))) for v in diff.values())
    print("max ppm",peak,"max log change",err,flush=True)
    info = dict(peak=peak,err=err,ms=times,labels=LABELS,comparison=diff)
    dest.with_name("storage.json").write_text(json.dumps(info))
    assert err<.001 and peak<.01
    dest.write_text(json.dumps(dict(summary="Full spectral grid with 32-bit storage, double precision transmission and likelihoods. Compared at "+str(len(diff))+" archived solutions.")))


if __name__=="__main__":
    run()
