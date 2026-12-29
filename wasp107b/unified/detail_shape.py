"""Condition on all 528 means and isolate the water minus methane measurement."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from band_forecast import estimate, summarize
from detail import conditional
from four_posterior import read
from marginal import spots
from native import stellar
from pair_noise import NAME
from passbands import U
from solve import best
from visit_shape import coordinates, diagnose


def shifts_for(lp,delta):
    primary = logsumexp(lp[:,:,1],axis=1)
    part = -.5*delta**2
    return np.column_stack([np.zeros(len(lp)),logsumexp(lp[:,:,1]+part,axis=1)-primary,
                            logsumexp(lp[:,:,0]-part,axis=1)-primary,
                            logsumexp(lp[:,:,0],axis=1)-primary])


def check_nodes(y,obs,op,h,diff,shifts,order):
    err = abs(shifts[:,3]-diff)
    hits = np.where(err>=1.e-6)[0]
    info = dict(maximum=err.max(),failed=hits.tolist(),steps=[],weights={})
    if order==96:
        assert not len(hits),info
        return hits,info
    assert order==192
    ix = np.unique(np.r_[hits,err.argmax()])
    prev = shifts[ix]
    for n in (384,768,1536):
        lp,v = stellar(y[ix],obs,op,h[None],n)
        new = shifts_for(lp,obs.data@h-v[:,:,0])
        step = abs(new-prev).max(0)
        info["steps"].append([n,*step[1:]])
        if step.max()<1.e-6:
            break
        prev = new
    assert step.max()<1.e-6,info
    print("nodes",len(hits),err.max(),n,step.max(),flush=True)
    return hits,info


def run(order,*sources):
    dest = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    f,_ = spots(int(order))
    origin = best("uNoGMix","noiseMix-omitG395HCS2+loss285+limited").y
    with np.load(U/"uRepeatPair/filter.npz") as a:
        np.testing.assert_array_equal(a["wave"],obs.wave)
        h = a["weights"]
    result = {}
    for s in sources:
        src,atoms,forecast = s.split(",")
        ref = read(src,"reference")
        with np.load(U/src/"draws.npz") as a:
            pi = a["pi"][a["take"]]
            lw,y = a["lw"],a["y"]
            mass = lw+ref["log_z"]
            take = a["take"]
            ll = a["ll"]
        ix = lambda label:ref["labels"].index(label)
        means = {"Edge":mass[:,ix("Edge-means")]}
        if atoms!="focused":
            with np.load(U/atoms/"draws.npz") as a:
                np.testing.assert_array_equal(take,a["take"])
                means.update(Transfer=mass[:,ix("Transfer-means")],Mix=means["Edge"]+a["shift"])
        truth = read(forecast,src if atoms=="focused" else "forecast")["results"]
        lp,measured = stellar(y,obs,op,h[None],int(order))
        primary = logsumexp(lp[:,:,1],axis=1)
        w = lp[:,:,1]-primary[:,None]
        shifts = shifts_for(lp,obs.data@h-measured[:,:,0])
        diff = ll[:,ix("Edge-native")]-ll[:,ix("Edge-means")]
        if "Transfer" in means:
            np.testing.assert_allclose(diff,ll[:,ix("Transfer-native")]-ll[:,ix("Transfer-means")],
                                       rtol=0.,atol=1.e-6)
        hits,audit = check_nodes(y,obs,op,h,diff,shifts,int(order))
        x,q,d,m,b = coordinates("",origin,y,f,(obs,op.T,h))
        delta = obs.data@h-measured[:,:,0]
        np.testing.assert_allclose(x-m,delta,rtol=0.,atol=1.e-7)
        weights = np.stack(list(means.values()),axis=1)
        rec = diagnose(x,q,d,m,b,weights-logsumexp(weights,axis=0),w,pi,list(means))
        for law,r in rec.items():
            prev = truth[law+"-means"]["lines"][NAME]
            np.testing.assert_allclose(r["axis_p"],prev["p"],atol=1.e-9,rtol=0.)
            logs,cov = estimate(means[law][:,None]+shifts+np.log(pi[:,None]),pi)
            v = summarize(logs)
            audit["weights"][law] = np.exp(v.log_weights[hits]).sum(0).tolist()
            if law!="Mix":
                np.testing.assert_allclose(v.log_z[[0,3]],[ref["log_z"][ix(law+"-"+s)]
                    for s in ("means","native")],atol=1.e-6,rtol=0.)
            r["integrals"] = np.stack([v.log_z,v.ess,v.peak,np.sqrt(np.diag(cov))],axis=1).tolist()
        result[src] = dict(axis=x,q=q,dim=d,model=ref["model"],values=rec,nodes=audit)
        print(src,[(k,round(64*r["axis_p"],5),round(r["radius_p"],5),r["supported"])
                   for k,r in rec.items()],flush=True)
        dest.with_name("detail.json").write_text(json.dumps(result,allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Water versus methane conditional on the means. Direction and remaining shape with both insertion orders. Previously examined data.")))


if __name__=="__main__":
    run(*sys.argv[1:])
