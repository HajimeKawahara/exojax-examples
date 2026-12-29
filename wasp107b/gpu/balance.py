"""Check the sum of two post-exploration nautilus proposals on the same prior cube."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import logsumexp,ndtr
from threadpoolctl import threadpool_limits

from evidence import Sampler,integrate


def combine(paths,draws):
    dim = len(draws[0]["free"])
    samplers = [Sampler(lambda x:x,lambda x:0.,n_dim=dim,filepath=path,resume=True) for path in paths]
    cubes = []
    for s,d in zip(samplers,draws):
        assert s.explored and s.discard_exploration and min(s.shell_n)>0
        x,w,_,blobs = s.posterior(return_blobs=True)
        cubes.append(x)
        n = d["log_weights"].shape[1]
        b = np.stack([blobs[k] for k in blobs.dtype.names],axis=1)
        np.testing.assert_allclose(b[:,n:],d["marks"])
        base = np.repeat(s.shell_log_v-np.log(s.shell_n),s.shell_n)
        np.testing.assert_allclose(w,base+logsumexp(b[:,:n],axis=1)-s.log_z,atol=1.e-8)
        shifted = b[:,:n]+base[:,None]
        raw = d["log_weights"]+d["log_evidence"]
        finite = np.max(b[:,:n],axis=1)>-1.e25
        offset = (shifted-raw)[finite]
        np.testing.assert_allclose(offset-offset[0],0.,atol=1.e-6)
    pooled,stats = [],[]
    with threadpool_limits(limits=1):
        for i,(d,x) in enumerate(zip(draws,cubes)):
            densities = []
            for j,s in enumerate(samplers):
                idx = s.shell_association(x)
                assert min(idx)>=0
                if i==j:
                    np.testing.assert_array_equal(idx,np.repeat(np.arange(len(s.bounds)),s.shell_n))
                densities.append((np.log(s.shell_n)-s.shell_log_v)[idx])
            log_frac = densities[i]-logsumexp(densities,axis=0)
            pooled.append(d["log_weights"]+d["log_evidence"]+log_frac[:,None])
    z = logsumexp(np.concatenate(pooled),axis=0)
    lw = np.concatenate(pooled)-z
    for d,row in zip(draws,pooled):
        weight = np.exp(d["log_weights"])
        stats.append(dict(share=np.exp(logsumexp(row,axis=0)-z).tolist(),
                          delta=(d["log_evidence"]-z).tolist(),
                          max_weight=weight.max(0).tolist(),ess=(1./(weight**2).sum(0)).tolist()))
    out = dict(log_weights=lw,log_evidence=z)
    for key in ("points","marks"):
        out[key] = np.concatenate([d[key] for d in draws])
    for key in ("free","labels","gas","directions"):
        if key in draws[0]:
            for d in draws[1:]:
                np.testing.assert_array_equal(draws[0][key],d[key])
            out[key] = draws[0][key]
    return out,dict(log_evidence=z.tolist(),ess=(1./np.exp(2*lw).sum(0)).tolist(),
                    max_weight=np.exp(lw).max(0).tolist(),runs=stats)


def fixture():
    mu = np.array([[.2,.3,.4],[.7,.8,.6],[.21,.3,.43]])
    width = np.array([.04,.07,.05])
    shift = 600.*np.arange(3)
    exact = np.log(np.sqrt(2.*np.pi)*width[:,None]*(
        ndtr((1.-mu)/width[:,None])-ndtr(-mu/width[:,None]))).sum(1)
    def target(x):
        return -.5*((x-mu)**2).sum(1)/width**2-shift,x
    paths,draws = [],[]
    with TemporaryDirectory() as tmp:
        for i in range(2):
            paths.append(Path(tmp)/f"{i}.h5")
            p,w,z,m,_ = integrate(lambda x:x,target,shift+(-1.)**i*np.array([4.,-3.,1.]),
                                  3,200,1076630+i,1800,paths[-1])
            draws.append(dict(log_weights=w,points=p,log_evidence=z,free=np.arange(3),marks=m))
        merged,stats = combine(paths,draws)
    delta = merged["log_evidence"]+shift-exact
    np.testing.assert_allclose(merged["points"],merged["marks"])
    np.testing.assert_allclose(delta,0.,atol=.14)
    return dict(errors=delta.tolist(),**stats)


def run(*jobs):
    path = Path(os.environ["MCEG_RESULT"])
    if jobs:
        roots = [Path("work/gpu")/job for job in jobs]
        draws = [dict(np.load(p/"posterior.npz")) for p in roots]
        data,stats = combine([p/"sampling.h5" for p in roots],draws)
        np.savez(path.with_name("posterior.npz"),**data)
        stats.update(jobs=jobs,labels=data["labels"].tolist())
    else:
        stats = fixture()
    path.with_name("balance.json").write_text(json.dumps(stats,indent=2))
    print("Pooled ESS",np.round(stats["ess"]),"Peak weights",np.round(stats["max_weight"],4),flush=True)
    path.write_text(json.dumps(dict(summary="Checked importance estimates across nautilus proposals. The estimates share all their draws with the separate runs.",
        metrics=dict(min_ess=dict(value=min(stats["ess"]),unit="samples"),
                     max_weight=dict(value=max(stats["max_weight"]),unit="fraction")))))


if __name__=="__main__":
    run(*sys.argv[1:])
