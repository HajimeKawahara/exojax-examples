"""Apply the original four-visit forecast checks with all MIRI channels."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import estimate, summarize, visit
from four_posterior import contamination, predict, read, selected, spots, U, VISITS
from solve import best
from visit_shape import check, coordinates, diagnose


def run(order,*sources):
    order = int(order)
    dest = Path(os.environ["MCEG_RESULT"])
    labels = ["Mix-omitG395H","Mix-dropG395H","Three-dropG395H","EqualHalf-dropG395H"]
    f,w = spots(order)
    key = "noiseThree-dropG395HCS2+loss285+limited"
    fit = best("uLeaveG395H",key)
    origin = fit.y/contamination(fit.p,3400)
    base = read("uReciprocal384","visits")["G395H"]["uLeaveG395H/"+key+"_545"]
    assert fit.p[1]==545
    results = {}
    for src in sources:
        with np.load(U/src/"draws.npz") as a:
            pi = a["pi"][a["take"]]
            y = a["y"]
            old = a["ll"][:,0]
            lw = a["lw"][:,0]
        cache = {}
        def value(rule,k):
            obs = selected(rule)
            v = obs.obs[k]
            if v not in cache:
                cache[v] = visit(y,obs.ix[k],v,order=order)[0]
            return cache[v]
        ll = np.stack([sum(value(l,k) for k in VISITS[1:]) for l in labels],axis=1)
        diff = abs(ll[:,0]-old).max()
        if order==96:
            assert diff<1.e-6,diff
        mass,cov = estimate(ll+(lw-old+np.log(pi))[:,None],pi)
        t = summarize(mass)
        lines = predict(src,order,weights=(labels,t.log_weights))
        log_z = read(src,"reference")["log_z"][0]+t.log_z
        if src.startswith("uVisits"):
            previous = read(src[:-3]+"Predict","forecast")["results"][labels[0]]["lines"]
            for k,r in lines[labels[0]]["lines"].items():
                np.testing.assert_allclose(r["p"],previous[k]["p"],atol=1.e-6,rtol=0.)
        x,q,d,m,b = coordinates("all",origin,np.vstack([origin,y]),f)
        point = check(x,q,d,m[0],b[0],w)
        np.testing.assert_allclose(point,[base[k] for k in point._fields],rtol=0.,atol=1.e-7)
        shape = diagnose(x,q,d,m[1:],b[1:],t.log_weights,w,pi,labels)
        for j,k in enumerate(labels):
            np.testing.assert_allclose([t.ess[j],t.peak[j]],
                [shape[k]["ess"][0],shape[k]["peak"][0]],rtol=1.e-7)
            lines[k].update(shape=shape[k],log_z=log_z[j],training=[t.ess[j],t.peak[j],np.sqrt(cov[j,j])])
        results[src] = dict(errors=diff,point=point._asdict(),forecasts=lines)
        print(src,[(k,round(r["combined_p"],5),r["supported"]) for k,r in shape.items()],flush=True)
        dest.with_name("transfer.json").write_text(json.dumps(results,allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Predict all of G395H from the other four complete visits. Check both atmospheric integrals, each limiting tail and stellar quadrature.")))


if __name__=="__main__":
    run(*sys.argv[1:])
