"""Design repeat contrasts with a different stellar map at every visit."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize
from scipy.stats import norm

from challenge import spectra
from hulls import support
from pairs import power, required, SIZE, sample
from passbands import U
from repeat import view
from trial import digest

assert digest(U/"depot/methods/support_separation/gap.py")=="e4b1171ee0adfa70d37c2c492d205d45d9092f00ed36c740713ff12e57a2a6ad"
from methods.support_separation.gap import search


def plan(d,rng):
    target = required(size=SIZE)
    goal = required(size=SIZE,goal=.81)
    count = lambda z,rho:max(1,int(np.ceil((1.-rho)/((d/z)**2-rho)))) if d*d>rho*z*z else None
    n = count(goal,0.)
    sims = sample(d*np.sqrt(n),SIZE,250000,rng)
    result = dict(one=power(d),min_independent=count(target,0.),max_rho=(d/target)**2,
                  n=n,nominal=power(d*np.sqrt(n)),cheaper=power(d*np.sqrt(n-1)),simulation=sims,
                  counts={str(r):count(goal,r) for r in (.01,.05,.2)})
    return result


def design(tag,law,bank,split,iterations,rng,variants=None):
    ix,v,x = view(tag,law)
    op = factorize(x,cholesky=v.L)
    if v.project is None:
        ix = ix[v.mask]
    if variants is None:
        variants = [(bank[ix],np.load(U/"uIP/stellar.npz")["ratios"][ix])]
    groups = []
    for y,r,*blocked in variants:
        disk = np.c_[np.ones(len(ix)),1.+.05*(r-1.)]
        if blocked:
            # Blocked flux over quiet stellar counts, before mixing.
            chord = 1.+.05*(blocked[0]/y[:,:,None]-1.)
            chord = np.concatenate([np.ones((*y.shape,1)),chord],axis=2)
        else:
            chord = np.broadcast_to(disk[:,None,:],(*y.shape,disk.shape[1]))
        groups.append((np.split(y,[split],axis=1),disk,np.split(chord,[split],axis=1)))

    def apply(y):
        raw = v.project@y if v.project is not None else y
        return np.asarray(op.apply(raw))
    def back(w):
        h = np.asarray(op.adjoint(w))
        return v.project.T@h if v.project is not None else h
    def ask(w,side):
        h = back(w)
        cases = [(support(h*m,d,z[side][:,i]),m,d,z[side][:,i])
                 for pair,d,z in groups for i,m in enumerate(pair[side].T)]
        s,m,d,z = max(cases,key=lambda item:item[0].value)
        y = m*z[:,s.chord]/(d@s.disk)
        np.testing.assert_allclose(h@y,s.value,atol=1.e-7,rtol=0.)
        return apply(y),max(item[0].upper for item in cases)

    a,b = groups[0][0]
    left,right = lambda w:ask(w,0),lambda w:ask(w,1)
    sol = search(apply(a),apply(b),left,right,steps=iterations,tol=.0002)
    out = dict(steps=sol.steps,lower=sol.lower,upper=sol.upper,n=len(v.data))
    if sol.weights is None:
        return out,None
    h = np.asarray(op.adjoint(sol.weights))
    np.testing.assert_allclose(h@v.cov@h,1.,atol=1.e-7)
    np.testing.assert_allclose(h@x,0.,atol=1.e-7)
    ma,mb = -left(-sol.weights)[1],right(sol.weights)[1]
    np.testing.assert_allclose(ma-mb,sol.lower,atol=1.e-7)
    alts = ["Mix-full","Transfer-full"] if law.endswith("-full") else ["reported","Edge","Transfer"]
    sd = {}
    for name in alts:
        _,other,_ = view(tag,name)
        np.testing.assert_array_equal(other.wave,v.wave)
        sd[name] = np.sqrt(h@other.cov@h)
    out.update(min_A=ma,max_B=mb,sd=sd,reference=plan(sol.lower,rng),
               worst=plan(sol.lower/max(sd.values()),rng))
    # For the mean of n independent visits these are one-sided critical values.
    s = max(sd.values())/np.sqrt(out["worst"]["n"])
    out.update(cut_A=mb+norm.isf(SIZE)*s,cut_B=ma-norm.isf(SIZE)*s)
    return out,h


def run(source,items,iterations="24"):
    dest = Path(os.environ["MCEG_RESULT"])
    raw = json.loads((U/source/"choices.json").read_text())
    bank = spectra(raw["A"]+raw["B"])
    rng = np.random.default_rng(710217)
    rows,weights = {},{}
    for label in items.split(","):
        tag,law = label.split("/")
        v,h = design(tag,law,bank,len(raw["A"]),int(iterations),rng)
        print(label,v["steps"],round(v["lower"],4),round(v["upper"],4),
              v.get("worst",{}).get("n"),flush=True)
        rows[label] = v
        if h is not None:
            weights[label] = h
        dest.with_name("plans.json").write_text(json.dumps(dict(source=source,tests=rows)))
    np.savez(dest.with_name("weights.npz"),**weights)
    dest.write_text(json.dumps(dict(summary="Single-instrument tests for fixed planetary sets with new disk and chord mixtures in each transit. Compare reference and worst noise.")))


if __name__=="__main__":
    run(*sys.argv[1:])
