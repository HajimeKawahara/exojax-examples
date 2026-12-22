"""Resolve individual line strength against bulk opacity on held-out sites."""

import sys
from functools import partial

import numpy as np
import pandas as pd

from exojax.utils.information import orthramp_compare,orthramp_gaussian
from rr_science import C,E
from strength_controls import FREE,SITE,TEST


def evaluate(d,key,t,names,compact=False):
    if "frame" in key and t!=SITE:
        return pd.DataFrame(),[]
    v = d["x"]-C*np.log(t)
    use = d["good"]&(abs(v)<=50.)&(d["tr"]>=.85)
    center = use&(abs(v)<=6.)
    if use.sum()<16:
        return pd.DataFrame(),[]
    white = d["white"](use)
    size = max(64,1 << (int(use.sum())-1).bit_length())
    def pad(a):
        return np.pad(white(a),[(0,size-use.sum()),(0,0)][:a.ndim])
    y = d["pred"]
    base = np.column_stack([y,y*v/50.,d["shift"]])
    g = d["response"]
    result = orthramp_gaussian(pad(d["resid"]),pad(base),
                               pad(np.column_stack([g[n] for n in TEST+FREE])),
                               np.ones(size),gaussian_modes=pad(d["control"]))
    r,a = result["normal_residual"],result["normal_responses"]
    def core(x):
        return np.mean(x[center]/d["tr"][center])/d["contrast"] if center.any() else np.nan
    rows = []
    raw = dict(**key,target=t,pixels=use.sum(),central=center.sum(),observed=core(d["resid"]))
    if compact:
        # The upper triangle preserves cross-terms for held-out fits.
        columns = ["weak",*FREE]
        m = np.asarray(a)[:,[0,*range(len(TEST),len(TEST)+len(FREE))]]
        normal = m.T@m
        gram = {k+"__"+j:normal[i,h] for i,k in enumerate(columns)
                for h,j in enumerate(columns) if h>=i}
        for i,k in enumerate(columns):
            rows.append(dict(**raw,proposal=k,change=core(g[k]),q=normal[i,i],score=m[:,i]@r))
        return pd.DataFrame([dict(**key,target=t,**gram)]),rows
    checks = dict(reference=[],width=FREE[:2],water=FREE[2:4],gases=FREE[4:],combined=FREE)
    fits = orthramp_compare(r,a[:,len(TEST):],a[:,:len(TEST)],np.ones(len(r)),
                            parameter_names=FREE,scenarios=checks)
    for scenario,b in fits.items():
        for i,name in enumerate(TEST):
            if name in ["hitran","ucl"] and t!=SITE:
                continue
            if scenario!="reference" and name!="weak":
                continue
            h,q = float(b["score"][i]),float(b["q"][i])
            old = float(result["q"][i])
            rows.append(dict(**raw,scenario=scenario,proposal=name,score=h,q=q,gain=2*h-q,
                             change=core(g[name]),retained=q/old if old>1.e-16 else np.nan))
    for i,name in enumerate(FREE,len(TEST)):
        h,q = float(result["score"][i]),float(result["q"][i])
        rows.append(dict(**raw,scenario="reference",proposal=name,score=h,q=q,gain=2*h-q,
                         change=core(g[name]),retained=1.))
    norm = d["tr"][use]*d["contrast"]
    sample = pd.DataFrame(dict(**key,target=t,v=v[use],tr=d["tr"][use],
                               residual=d["resid"][use]/norm,
                               **{n:g[n][use]/norm for n in ["weak",*FREE[:4],"c17","HITEMP"]}))
    return sample,rows


if __name__=="__main__":
    name,order,*tags = sys.argv[1:]
    compact = "--normal" in tags
    if compact:
        tags.remove("--normal")
    calculate = partial(evaluate,compact=compact)
    if order=="eso":
        from eso_science import run
        run(name,"waterScale",[32],[0],True,calculate)
    else:
        from rr_heads import run
        sites = pd.read_csv(E/"strength_controls.csv")
        keep = sites.loc[sites.order==int(order),"site"]
        mode = ["direct"]+(["std=0"] if "rrSlit" in tags else [])
        run(name,"waterScale",int(order),["flux",*TEST,*FREE],
            mode+["sites="+",".join(map(str,keep)),*tags,"instCO.csv"],calculate)
