"""Test changes of atmosphere that would improve fixed line checks."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

from detail import conditional, layout, U
from errors import selected
from orthogonal import clean
from solve import best, LOWER, UPPER, STEP, SCALE, START
from methods.box_diagnostic.extrema import minimum


def cases():
    base = "CS2+loss285+limited"
    for law,job,control in (("Mix","uMixPairs","uCrossLaw"),
                            ("Transfer","uTransferPairs","uWide")):
        for tag in ("fixATMO","fixNEMESIS","noCH4"):
            yield job,law,base+"+"+tag
        yield control,law,base
    for law,job in (("Mix","uLowMix"),("Three","uWeakRetry")):
        for amount in ("ppb30","ppb70"):
            yield job,law,amount
    for suffix in ("","+noCH4"):
        yield "uScaleRefits","Three",base+suffix


def residual(obs,p,y):
    return np.r_[obs.residual(y),(p[10:12]-START[10:12])/SCALE[10:12]]


def run(source=None):
    out = Path(os.environ["MCEG_RESULT"])
    match,op = conditional()
    ix = layout()[0]["G395H"][match.mask]
    names,w,c,*_ = clean(match,op)
    w,inv = w[:11],np.linalg.inv(c[:8,:8])
    assert names[3]=="CH4"
    cutoff = json.loads((U/"uLinePoints/tests.json").read_text())["threshold"]
    def score(y):
        h = w@(match.data-y[ix])
        return dict(z=h.tolist(),peak=max(abs(h)),joint=chi2.sf(h[:8]@inv@h[:8],8))

    if source:
        from carbon import Sulfur
        from family import hypothesis
        from low_ch4 import model
        engine = Sulfur()
        saved = json.loads((U/source/"limits.json").read_text())
        temperature = None
    rows = {}
    def order(row):
        job,law,tag = row
        return best(job,"noise"+law+"-full"+tag).p[1]
    for job,law,tag in sorted(cases(),key=order):
        obs = selected(law+"-full")
        name = "noise"+law+"-full"+tag
        sol = best(job,name)
        p,t = sol.p,int(sol.p[1])
        key = job+"/"+name+"_"+str(t)
        r = residual(obs,p,sol.y)
        np.testing.assert_allclose(r@r,sol.cost,atol=1.e-6,rtol=0.)
        point = score(sol.y)
        if source:
            if t!=temperature:
                tables = engine.load(t)
                temperature = t
            hypo,f = model(engine,tag) if tag.startswith("ppb") else hypothesis(engine,tag,3400)
            fn = hypo.forward(engine,tables,t,f)
            np.testing.assert_allclose(fn(p),sol.y,atol=1.e-5,rtol=0.)
            _,free,lo,hi = hypo.parameters(p,obs)
            np.testing.assert_array_equal(free,sol.free)
            checks = {}
            for label,a in saved[key]["bounds"].items():
                for frac in (1.,.5,.25,.125):
                    v = p+frac*np.array(a["step"])
                    assert v[6]==p[6] and np.all(v[free]>=lo[free]-1.e-8) and np.all(v[free]<=hi[free]+1.e-8)
                    if sum(10.**v[3:10])+10.**v[22]>.75:
                        continue
                    y = fn(v)
                    z = residual(obs,v,y)
                    trial = score(y)
                    checks[label+"/"+str(frac)] = dict(dq=z@z-r@r,**trial,
                        passed=bool(z@z<=r@r+3. and trial["peak"]<cutoff and trial["joint"]>.05))
            rows[key] = dict(**point,checks=checks)
            continue
        ixp = sol.free!=6
        free = sol.free[ixp]
        low,high = LOWER.copy(),UPPER.copy()
        low[15:20],high[15:20] = -.05,.05
        a,b = (low[free]-p[free])/STEP[free],(high[free]-p[free])/STEP[free]
        assert max(a)<=1.e-8 and min(b)>=-1.e-8
        l = np.zeros((11,len(r)))
        l[:,:len(match.mask)] = w@obs.obs["G395H"].L[match.mask]
        h = l@r
        np.testing.assert_allclose(h,point["z"],atol=1.e-7)
        lines = inv@h[:8]/np.sqrt(h[:8]@inv@h[:8])
        limits = {}
        with np.load(U/"uTangent/jac.npz") as file:
            matrices = {"fit":sol.jac}
            if key in file:
                matrices["centered"] = file[key]
        for method,jac in matrices.items():
            design = jac[:-1,ixp]*STEP[free]
            for k,axis in (("methane",np.sign(h[3])*l[3]),("joint",lines@l[:8])):
                for scale in (.1,.5,np.inf):
                    lower,feasible,x = minimum(-design,r,axis@design,np.maximum(a,-scale),
                                              np.minimum(b,scale),r@r+3.)
                    z = r+design@x
                    value = axis@r
                    assert lower<=feasible+1.e-7 and z@z<=r@r+3.000001
                    np.testing.assert_allclose(value+feasible,axis@z,atol=1.e-7)
                    step = np.zeros_like(p)
                    step[free] = STEP[free]*x
                    limits[f"{method}/{k}/{scale}"] = dict(lower=value+lower,
                        feasible=value+feasible,dq=z@z-r@r,step=step.tolist())
        rows[key] = dict(**point,bounds=limits)
    name = "replay" if source else "limits"
    out.with_name(name+".json").write_text(json.dumps(rows,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Methane and joint line checks for fixed methane with a three-unit Q allowance. Linear bounds and nonlinear trials have different scope.")))


if __name__=="__main__":
    run(*sys.argv[1:])
