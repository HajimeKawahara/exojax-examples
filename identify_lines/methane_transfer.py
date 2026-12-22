"""Predict local changes from methane constraints outside the listed regions."""

import sys

import numpy as np
import pandas as pd

from exojax.utils.information import orthramp_gaussian
from rr_science import C


def project(d,use,templates,local=False):
    w = d["white"](use)
    n = int(use.sum())
    size = max(64,1<<(n-1).bit_length())
    def pad(a):
        return np.pad(w(a),[(0,size-n),(0,0)][:a.ndim])
    x = d["x"]
    x = (x-x[use].mean())/np.ptp(x[use])
    y,g = d["pred"],d["response"]
    b = np.polynomial.legendre.legvander(x,1 if local else 6)
    jac = np.column_stack([b*y[:,None],d["shift"]])
    # Remove the methane abundance mode from the R(50) nuisance library.
    modes = [v for k,v in g.items() if k.startswith("blend_") and not k.startswith("blend_methane")]
    for k in ("power","displace"):
        if k in g:
            modes.append(g[k])
    ctrl = np.column_stack([d["control"][:,:6],*modes])
    a = orthramp_gaussian(pad(d["resid"]),pad(jac),pad(np.column_stack(templates)),
                          np.ones(size),gaussian_modes=pad(ctrl))
    return np.asarray(a["q"]),np.asarray(a["score"])


def train(d,change):
    mask = d["train"]&(d["tr"]>=.85)
    # Alternate 200 km/s blocks. The preliminary calibration uses both halves.
    block = (d["x"]//200).astype(int)%2
    fits = []
    for use in (mask,mask&(block==0),mask&(block==1)):
        if use.sum()<32:
            return None
        q,h = project(d,use,[change])
        fits.append((q.item(),h.item()))
    q,h = np.array(fits).T
    if q.min()<=1.e-10:
        return None
    a = np.clip(h/q,-1.,1.)
    cv = a[2]*(2.*h[1]-a[2]*q[1])+a[1]*(2.*h[2]-a[1]*q[2])
    return dict(controls=mask.sum(),q=q[0],score=h[0],fixed=2*h[0]-q[0],
                factor=1.-.25*a[0],even=1.-.25*a[1],odd=1.-.25*a[2],cross_gain=cv)


def evaluate(d,key,t,names):
    g = d["response"]
    chain = "low_ch4" in g
    change = g["low_ch4" if chain else "reduced"]
    if "estimate" not in d:
        d["estimate"] = train(d,change)
    fit = d["estimate"]
    if fit is None:
        return pd.DataFrame(),[]
    v = d["x"]-C*np.log(t)
    use = d["good"]&(d["tr"]>=.85)&(abs(v)<=50.)
    core = use&(abs(v)<=6.)
    # Keep the off-site coefficients even when the core is masked.
    record = pd.DataFrame([dict(**key,target=t,**fit)])
    if core.sum()<2 or use.sum()<12:
        return record,[]
    a = 4.*(1.-fit["factor"])
    variants = dict(reduced=change,transfer=a*change)
    if chain:
        variants.update(linked=g["linked"],network=g["network"],
                        combined=g["linked"]+a*(g["low_and_linked"]-g["linked"]),
                        mixing=g["lab"]+a*change)
    elif "revert" in g:
        variants.update(original=g["revert"],both=g["revert"]+a*change)
    q,h = project(d,use,list(variants.values()),True)
    def avg(x):
        return np.mean(x[core]/(d["tr"][core]*d["contrast"]))
    detail = dict(**key,target=t,n=use.sum(),core=core.sum(),factor=fit["factor"],
                  cross_gain=fit["cross_gain"],obs=avg(d["resid"]))
    rows = [dict(**detail,proposal=k,change=avg(r),q=b,gain=2.*s-b)
            for (k,r),b,s in zip(variants.items(),q,h)]
    return record,rows


if __name__=="__main__":
    name,source,code,*args = sys.argv[1:]
    if code=="eso":
        from eso_science import run
        run(name,source,list(map(int,args[0].split(","))),[60000],len(args)>1,evaluate)
    else:
        from rr_heads import run
        labels = [k for k in np.load(f"data/{source}_A.npz") if k!="grid" and not k.startswith("blend_")]
        run(name,source,int(code),labels,args,evaluate)
