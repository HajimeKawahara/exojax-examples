"""Measure separability of nearby CO, water and methane profiles."""

import sys

import numpy as np
import pandas as pd

from check_atlas import C
from exojax.utils.information import orthramp_compare, orthramp_gaussian


def evaluate(d,key,t,names):
    v = d["x"]-C*np.log(t)
    use = d["good"]&(abs(v)<=50.)&(d["tr"]>=.85)
    if t not in (2.34465,2.34201,2.32392,2.32248,2.29338,2.29393) or use.sum()<12:
        return pd.DataFrame(),[]
    white = d["white"](use)
    size = max(64,1<<(int(use.sum())-1).bit_length())
    def pad(a):
        return np.pad(white(a),[(0,size-use.sum()),(0,0)][:a.ndim])
    y,g = d["pred"],d["response"]
    tests = ["weaken","sharpen","no_ch4"]
    water = tests[:2]
    if t==2.34465:
        water += ["all_weaken","all_sharpen"]
        tests += water[2:]
    co = []
    if t in (2.32392,2.32248):
        co += ["co_weak","co_sharp"]
    if t<2.34:
        co += ["lab","pressure","narrow"]
    tests += co
    base = np.column_stack([y,y*v/50.,d["shift"]])
    modes = np.column_stack([g[n] for n in tests])
    a = orthramp_gaussian(pad(d["resid"]),pad(base),pad(modes),np.ones(size),
                          gaussian_modes=pad(d["control"]))
    r,b = a["normal_residual"],a["normal_responses"]
    scenarios = dict(reference=[],methane=["no_ch4"],steam=water,other=water+["no_ch4"])
    if co:
        scenarios.update(carbon=co,gases=co+["no_ch4"],both=water+co)
    if t==2.34465:
        scenarios["leader"] = water[:2]
    results = orthramp_compare(r,b,b,np.ones(len(r)),parameter_names=tests,scenarios=scenarios)
    gram = np.asarray(b.T@b)
    meta = dict(**key,target=t,central=(use&(abs(v)<=6.)).sum(),pixels=use.sum())
    cos = {f"{x}_{y}":gram[i,j]/np.sqrt(gram[i,i]*gram[j,j]) for i,x in enumerate(tests)
           for j,y in enumerate(tests) if i<j and gram[i,i]*gram[j,j]>1.e-25}
    rows = []
    for case,out in results.items():
        for i,n in enumerate(tests):
            if n in scenarios[case]:
                continue
            h,q = float(out["score"][i]),float(out["q"][i])
            rows.append(dict(**meta,proposal=n,scenario=case,q=q,score=h,projected=2*h-q,
                             retained=q/gram[i,i] if gram[i,i]>1.e-15 else np.nan))
    return pd.DataFrame([dict(**meta,**cos)]),rows


if __name__=="__main__":
    name,source,order,*args = sys.argv[1:]
    if "," in order:
        from eso_science import run
        run(name,source,list(map(int,order.split(","))),[0],True,evaluate)
    else:
        from rr_heads import run
        run(name,source,int(order),args[0].split(","),args[1:],evaluate)
