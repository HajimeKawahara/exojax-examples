"""How surprising is the move from fitted means to the same uncompressed data?"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.stats import chi2

from forecast import read, ROOT
from observations import inputs, means, matched, total, Observation
from model import NAMES, SCALE, START


def compare(obs,ref,tag,free):
    p = ref[tag+"_p"]
    jac = ref[tag+"_native_jac"]*SCALE[:12]
    prior = (START[10:12]-p[10:12])/SCALE[10:12]
    def fit(o):
        x = np.vstack([o.white(o.observe(jac)),np.eye(12)[10:]])[:,free]
        r = np.r_[o.residual(ref[tag+"_y"]),prior]
        return x.T@x, np.linalg.lstsq(x,r,rcond=1.e-12)[0]
    (b,low),(n,high) = map(fit,obs)
    # For GLS on nested projections the covariance of the change is
    # V_low - V_high, since the two estimates share the full-data error.
    vals,u = eigh(n-b,b)
    assert vals.min()>-1.e-7
    keep = vals>1.e-8
    vals,u = vals[keep],u[:,keep]
    var = vals/(1.+vals)
    delta = high-low
    z = (u.T@b@delta)/np.sqrt(var)
    v = (u*var)@u.T
    np.testing.assert_allclose(v,np.linalg.inv(b)-np.linalg.inv(n),rtol=1.e-5,atol=1.e-6)
    err = np.sqrt(np.diag(v))
    stats = {NAMES[j]:dict(change=d*SCALE[j],sigma=s*SCALE[j],z=d/s)
             for j,d,s in zip(free,delta,err)}
    return dict(parameters=stats,dof=len(z),distance2=z@z,p=chi2.sf(z@z,len(z)),
                information_nats=.5*np.log1p(vals).sum(),extra_to_means=vals.tolist(),
                modes=z.tolist())


def run():
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    ref = read("isoMeans/fits.npz")
    native = read("isoNative/fits.npz")
    results = {}
    for name in ("correlated","formal","broad","base","ld"):
        c = total(g,name)
        for cut in (0.,.99):
            bins,cols = matched(g,cut)
            obs = means(g,c,bins),Observation(y,c,g["wave"],mask=cols)
            for case,tag,free in [("all","uniform",np.arange(12)),
                        ("five","uniform",np.r_[0:8,10:12]),("loss","CH4step",np.arange(12))]:
                label = name+("_strict" if cut else "")+"_"+case
                r = compare(obs,ref,tag,free)
                if label in ("correlated_all","correlated_loss"):
                    r["nonlinear"] = dict(zip(NAMES[:12],(native[tag+"_p"]-ref[tag+"_p"])[:12]))
                results[label] = r
                print(label,"p",round(r["p"],4),"information",round(r["information_nats"],4),
                      "z",np.round([v["z"] for v in r["parameters"].values()],2),flush=True)
    out.with_name("update.json").write_text(json.dumps(results,indent=2))
    out.write_text(json.dumps(dict(summary="Local joint parameter change on the same samples. Use nonlinear fits for physical values.",
            metrics={k:dict(value=v["p"],unit="linear Gaussian tail") for k,v in results.items()})))


if __name__=="__main__":
    run()
