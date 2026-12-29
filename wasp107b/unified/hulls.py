"""Can an omitted transit agree with any trained spectrum and mixed stellar colors?"""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

from passbands import U, Sample, VISITS
from solve import contamination
from trial import digest

assert digest(U/"depot/methods/spectral_separation/separation.py")=="1436f20cdf6f20e666d08029064a921545b94edf7952940cca05926464f085a1"
assert digest(U/"depot/methods/stellar_mixture/mixture.py")=="7c95360845c60701d9cee249ab148e8c6f55e4e55c73d5e3d91c753a7a9d0473"
sys.path.insert(0,str(U/"depot"))
from methods.spectral_separation.separation import separate
from methods.stellar_mixture.mixture import support


def models(jobs,target):
    # All temperatures and starts retained by each fit, with stellar colors
    # removed before fitting the independently mixed chord and disk.
    for item in jobs:
        job,_,fixed = item.partition("/")
        table = json.loads((U/job/"scores.json").read_text())
        with np.load(U/job/"fits.npz") as f:
            for name,info in table.items():
                if not info["status"] or info["optimality"]>20 or "split" in name:
                    continue
                if job.startswith("uExcluded") and not name.startswith(target+"T"):
                    continue
                p = np.asarray(info["p"])
                if job.startswith("uExcluded"):
                    assert p[15+VISITS.index(target)]==0.
                y = f[name+"_y"]
                if p[15:20].any():
                    t = int(fixed) if fixed else int(name.partition("_")[0][-4:])
                    y = y/contamination(p,t)
                yield y


def check(v,x,depth,colors,frac):
    star = 1.+frac*(colors-1.)
    vertices = (star[:,:,None]/star[:,None,:]).reshape(len(star),-1) if frac else star[:,:1]
    bank = (depth[:,:,None]*vertices[:,None,:]).reshape(len(depth),-1)
    # The finite hull supplies only a direction. Bound all intermediate
    # disk mixtures along it separately, including mixed hot and cool regions.
    sol = separate(v.data[:,None],bank,v.cov,nuisance=x,tol=1.e-5)
    assert sol.status=="separated"
    h = sol.weights
    np.testing.assert_allclose([h@v.cov@h],1.,rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(h@x,0.,rtol=0.,atol=1.e-10)
    high = max(support(h*m,star,star).upper for m in depth.T)
    assert high>=np.max(h@bank)-1.e-7
    distance = max(0.,h@v.data-high)
    # The direction depends on the data. Compare to the norm of all
    # whitened noise outside the continuum, not a scalar Gaussian tail.
    df = len(h)-x.shape[1]
    return dict(lower_q=distance**2,df=df,upper_tail=chi2.sf(distance**2,df),
                endpoint_q=sol.upper**2,scale_needed=distance/np.sqrt(chi2.ppf(.95,df)),
                weights=h.tolist())


def main(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    ratios = np.load(U/"uIP/stellar.npz")["ratios"]
    record = {}
    for k in VISITS[1:]:
        planets = np.column_stack(list(models(jobs,k)))
        for case,opt in [("reported",{}),("correlated",dict(law="correlated")),
                         ("inner",dict(cut="inner")),("full",dict(cut="full")),
                         ("central",dict(omit={"MIRI":[(0.,5.55),(9.,20.)]}))]:
            if case in ("full","central") and k!="MIRI":
                continue
            if case=="inner" and k not in ("SOSS","MIRI"):
                continue
            obs = Sample(subset=(k,),level="poly",**opt)
            v = obs.obs[k]
            ix = obs.ix[k][v.mask]
            vals = {f:check(v,obs.design[k],planets[ix],ratios[ix],f) for f in [0.,.05,.10,.20]}
            key = k+case
            record[key] = dict(planets=planets.shape[1],results=vals)
            out.with_name("hulls.json").write_text(json.dumps(record))
            print(key,planets.shape[1],len(ix),np.round([a["lower_q"] for a in vals.values()],1),flush=True)
    out.write_text(json.dumps(dict(summary="Lower bounds on residuals over a finite set of planets and continuous disk and chord mixtures. Conditional full-noise norm checks.")))


if __name__=="__main__":
    main(*sys.argv[1:])
