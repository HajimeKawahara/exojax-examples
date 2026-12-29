"""Fixed two-band repeat forecasts on the released WASP-107 b passbands."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize
from scipy.stats import norm

from hulls import support
from repeat import view, U
from repeat_line import plan, read
from solve import contamination


def spectra(jobs):
    for job in jobs:
        rows = read(job,"scores")
        with np.load(U/job/"fits.npz") as f:
            for k,r in rows.items():
                label,t = k.rsplit("_",1)
                if job in ("uLevelProfiles","uShiftProfiles"):
                    if "gap-" in label or "split" in label:
                        continue
                    group = 3
                else:
                    if "TwoScales" in k or not label.endswith(("ppb30","off","CS@30","CS@0")):
                        continue
                    group = 2 if "Short" in k else 1
                    if job=="uWeakRetry" and t=="510" and "Three" in k:
                        group = 0
                q = min(x["cost"] for a,x in rows.items() if a.rsplit("_",1)[0]==label)
                if r["cost"]>q+4.:
                    continue
                p = np.array(r["p"])
                assert r["status"]>0 and r["optimality"]<20 and abs(p[15:20]).max()<=.05000001
                fitted = f[k+"_y"]
                yield group,job+"/"+k,fitted/contamination(p,3400),fitted


def level(tag,stars,y,old,weights,reverse=False):
    # Mix agrees with Three outside F322W2. Red slope and continua are free here.
    ix,v,x = view(tag,"Mix-full")
    _,other,_ = view(tag,"Transfer-full")
    np.testing.assert_array_equal(v.data,other.data)
    if tag=="MIRI":
        x = np.c_[x,np.maximum(v.wave-10.5,0.)]
    w = stars["wave"][ix]
    lo,hi = (6.49,6.94) if tag=="MIRI" else (4.55,4.85)
    step = v.observe(((w>=lo)&(w<=hi)).astype(float))
    if tag in ("F444W","MIRI"):
        assert step.sum()==(20 if tag=="F444W" else 3)
    op = factorize(x,cholesky=v.L)
    a = np.asarray(op.apply(step))
    h = np.asarray(op.adjoint(a))/(a@a)
    np.testing.assert_allclose(h@x,0.,atol=1.e-7)
    np.testing.assert_allclose(h@step,1.,atol=1.e-8)
    sd = np.sqrt([h@z.cov@h for z in (v,other)])
    np.testing.assert_allclose(sd[0]*np.linalg.norm(a),1.,atol=1.e-7)
    weights[tag],weights[tag+"_wave"] = h,v.wave
    if v.project is not None:
        raw = v.project.T@h
    else:
        raw = np.zeros(len(w))
        raw[v.mask] = h
    np.testing.assert_allclose(raw@y[ix],h@v.observe(y[ix]),atol=1.e-7,rtol=0.)
    disk = np.c_[np.ones(len(w)),1.+.05*(stars["ratios"][ix]-1.)]
    sign = 1. if tag=="F444W" else -1.
    if reverse:
        sign *= -1.
    bounds = np.array([support(sign*raw*m,disk,disk)[:2] for m in y[ix].T])
    fit = sign*raw@old[ix]
    quiet = sign*raw@y[ix]
    assert np.all(bounds[:,1]+1.e-6>=np.maximum(fit,quiet))
    return sign*h@v.data,sd,np.c_[bounds,quiet,fit]


def run(*jobs):
    dest = Path(os.environ["MCEG_RESULT"])
    groups,names,y,old = zip(*spectra(jobs))
    assert groups.count(0)==2
    stars = dict(np.load(U/"uIP/stellar.npz"))
    weights,series,tests = {},{},{}
    for tag in ("F444W","MIRI","native","means","sing"):
        series[tag] = level(tag,stars,np.stack(y,axis=1),np.stack(old,axis=1),weights)
    np.testing.assert_allclose(series["native"][1],series["native"][1][0])
    assert series["means"][1][0]+1.e-7>=series["native"][1][0]
    rng = np.random.default_rng(100746)
    for tag in ("F444W","MIRI","pair","native","means","sing"):
        pair = tag=="pair"
        terms = ["F444W","MIRI"] if pair else [tag] if tag in ("F444W","MIRI") else ["F444W",tag]
        data,std,model = zip(*(series[k] for k in terms))
        scale = 1./np.array(std)[:,0]/np.sqrt(2.) if pair else np.ones(len(terms))
        obs = scale@data
        sd = np.linalg.norm(scale[:,None]*std,axis=0)
        estimates = np.tensordot(scale,model,axes=1)
        if pair:
            np.testing.assert_allclose(sd[0],1.,atol=1.e-7)
        for g in sorted(set(groups)):
            take = np.flatnonzero(np.array(groups)<=g)
            f,u,q,s = estimates[take].T
            d = (obs-u.max())/sd.max()
            r = dict(n=len(take),data=obs,sd=sd,upper=u.max(),feasible=f.max(),gap=d,
                     witness=names[take[f.argmax()]],quiet=[q.min(),q.max()],fit=[s.min(),s.max()])
            if d>0:
                for fraction in (1.,.5):
                    trial = plan(d*fraction,rng)
                    error = sd.max()/np.sqrt(trial["n"])
                    limit = u.max()+norm.isf(.01)*error
                    mu = u.max()+fraction*(obs-u.max())
                    np.testing.assert_allclose(norm.cdf((mu-limit)/error),trial["nominal"])
                    r[str(fraction)] = dict(mean=mu,above=limit,plan=trial)
            tests[tag+"/"+str(g)] = r
            print(tag,g,len(take),round(d,4),round((obs-f.max())/sd.max(),4),flush=True)
    if max(groups)==3:
        with np.load(U/"uLevelRepeat/weights.npz") as before:
            for k,w in weights.items():
                np.testing.assert_allclose(w,before[k],rtol=0.,atol=1.e-9)
        for k,r in read("uLevelRepeat","levels")["tests"].items():
            for field in ("data","sd","upper","feasible","gap","fit"):
                np.testing.assert_allclose(tests[k][field],r[field],atol=1.e-7,rtol=0.)
    np.savez(dest.with_name("weights.npz"),**weights)
    result = dict(planets=dict(zip(names,groups)),tests=tests)
    dest.with_name("levels.json").write_text(json.dumps(result,allow_nan=False,default=lambda x:x.tolist()))
    dest.write_text(json.dumps(dict(summary="New-visit power for high F444W, low MIRI and F444W minus G395H. Fixed passbands and responses. No significance on the selected pair.")))


if __name__=="__main__":
    run(*sys.argv[1:])
