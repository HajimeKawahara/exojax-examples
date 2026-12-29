"""Audit the attainable rejection power using only the archived forecast experiment."""
import json
import os
from pathlib import Path

from falsify import directed,robust
from register import worst_case
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh,cholesky,solve_triangular
from scipy.special import ndtri,ndtr
from criteria import ALPHA,LEVEL
from forecast import read

def point(x,h,l,idx):
    # Witness in the convex hull. Use only the distance of a feasible
    # pair for an upper power bound. The optimizer need not be exact.
    a,b=x["loc"][h,0],x["loc"][l,idx]
    u,v=x["shifts"][h],x["shifts"][l]
    M=np.vstack([a+u,-b,-v]).T
    y=solve_triangular(cholesky(x["cov"][l],lower=True),M,lower=True)
    group=np.repeat(np.arange(3),[len(u),len(b),len(v)])
    C=np.eye(3)[group].T
    w=np.zeros(len(group))
    w[[0,len(u),len(u)+len(b)]]=1.
    gram=y.T@y
    f=minimize(lambda z:z@gram@z,w,method="SLSQP",jac=lambda z:2.*gram@z,
            bounds=[(0.,1.)]*len(w),constraints=dict(type="eq",fun=lambda z:C@z-1.,jac=lambda z:C),
            options=dict(ftol=1.e-12,maxiter=750))
    w=np.maximum(f.x,0.)
    w/=(C@w)[group]
    np.testing.assert_allclose(C@w,1.,atol=1.e-12)
    d=np.linalg.norm(y@w)
    s=y@w@ y
    gap=sum(min(s[group==j]) for j in range(3))/max(d,1.e-16)
    return d,gap,w

def witness(x,h,l,idx):
    d,gap,w = point(x,h,l,idx)
    ratio = np.sqrt(eigh(x["cov"][h],x["cov"][l],eigvals_only=True)[0])
    # A single challenger and one law suffice for a Neyman-Pearson bound.
    # Mixing challengers or changing laws below only bounds scalar thresholds.
    row = dict(distance=d,margin=gap,weights=w.tolist(),ratio=ratio,
               signed=ndtr(d+ndtri(ALPHA)*ratio))
    if h==l and len(idx)==1:
        row.update(any_test=ndtr(d+ndtri(LEVEL)))
    return row


def alternative(x,start):
    # Freeze even the empirical inflation and displaced controls. No data are read.
    q = {k:v.copy() for k,v in x.items()}
    q["axes"][0] = robust(x,start)
    m,t,s = directed(q,q["axes"])
    q.update(projected=m,translations=t,sd=s)
    q["lo"][0] = (m[:,0,0]+t[:,:,0].min(1)+ndtri(ALPHA)*s[:,0]).min()
    a = ndtr((q["lo"][0]-m[:,1:5,None,0]-t[:,None,:,0])/s[:,None,None,0])
    return dict(pre_veto=a.min(),post_veto=worst_case(q)["optimized"],axis=q["axes"][0].tolist())


def run():
    out = Path(os.environ["MCEG_RESULT"])
    result,metrics = {},{}
    for gas in ("CO","CH4"):
        x = read("register/"+gas+".npz")
        idx = [1,2,3,4]
        t = list(x["variants"]).index("temporal")
        l = list(x["variants"]).index("narrow")
        by_law = {k:{tag:witness(x,i,i,[j]) for j,tag in enumerate(x["names"][1:5],1)}
                  for i,k in ((0,"correlated"),(t,"temporal"))}
        bound = min(v["any_test"] for a in by_law.values() for v in a.values())
        signed = witness(x,t,l,idx)
        ref = worst_case(x)
        revised = [alternative(x,a) for a in x["axes"][:2]]
        power = max(k["post_veto"]["power"] for k in revised)
        assert max(power,ref["optimized"]["power"],ref["halves"]["power"])<=signed["signed"]<=bound
        result[gas] = dict(any_test=bound,rivals=by_law,signed=signed,registered=ref,candidates=revised)
        metrics[gas] = dict(value=bound,unit="probability upper bound")
        print(gas,bound,signed["signed"],ref["optimized"]["power"],power,flush=True)
    out.with_name("bounds.json").write_text(json.dumps(result,indent=2))
    out.write_text(json.dumps(dict(summary="Conditional ceilings on worst-case rejection power for the fixed registered forecast family. No new observations or decisions.",
                                   metrics=metrics)))


if __name__=="__main__":
    run()
