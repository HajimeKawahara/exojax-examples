"""Measure the independent information in overlapping spectral responses."""

import sys

import numpy as np
import pandas as pd

from check_atlas import C
from exojax.utils.information import orthramp_compare, orthramp_gaussian


def evaluate(d,key,t,names):
    if t==2.07405:
        test = ["no_four","no_matched","twice"]
        gases = ["no_other","w24","no_ch4","no_nh3","no_co2"]
        cases = dict(line=["line"],water=["line","bulk"],gases=gases,
                     full=["line","bulk",*gases])
    elif t==2.14736:
        test = ["proposal","pair","no_third","no_pair","lab","lab_more","three"]
        gases = ["blue","warm","no_ch4"]
        if "ch_blue" in names:
            gases += ["ch_blue","ch_red","ch_core","highj","no_h2s","no_nh3"]
        else:
            gases.append("cut")
        cases = dict(background=gases,other_pair=[*gases,"pair"],other_line=[*gases,"proposal"])
    else:
        return pd.DataFrame(),[]
    v = d["x"]-C*np.log(t)
    good = d["good"]&(abs(v)<=50.)&(d["tr"]>=.85)
    if good.sum()<12:
        return pd.DataFrame(),[]
    meta = dict(**key,target=t,pixels=good.sum(),central=(good&(abs(v)<=6.)).sum())
    whiten = d["white"](good)
    size = max(64,1 << (int(good.sum())-1).bit_length())
    def pad(a):
        return np.pad(whiten(a),[(0,size-good.sum()),(0,0)][:a.ndim])
    y = d["pred"]
    base = np.column_stack([y,y*v/50.,d["shift"]])
    free = sorted(set(sum(cases.values(),[])))
    modes = np.column_stack([d["response"][k] for k in test+free])
    answer = orthramp_gaussian(pad(d["resid"]),pad(base),pad(modes),np.ones(size),
                               gaussian_modes=pad(d["control"]))
    r,x = answer["normal_residual"],answer["normal_responses"]
    u = x[:,:len(test)]
    fits = orthramp_compare(r,x[:,len(test):],u,np.ones(len(r)),parameter_names=free,
                            scenarios=dict(reference=[],**cases))
    gram = np.asarray(x.T@x)
    rows = []
    for scenario,a in fits.items():
        for i,k in enumerate(test):
            if k in cases.get(scenario,[]):
                continue
            q,h = float(a["q"][i]),float(a["score"][i])
            rows.append(dict(**meta,scenario=scenario,proposal=k,q=q,score=h,gain=2*h-q,
                             retained=q/gram[i,i] if gram[i,i]>1.e-14 else np.nan))
    cos = {k:gram[0,i]/np.sqrt(gram[0,0]*gram[i,i]) for i,k in enumerate(test+free)
           if i and k not in test[:i] and gram[i,i]>1.e-14}
    return pd.DataFrame([dict(**meta,**cos)]),rows


if __name__=="__main__":
    kind,name,source,order,*args = sys.argv[1:]
    if kind=="eso":
        from eso_science import run
        run(name,source,[int(order)],list(map(int,args)),False,evaluate)
    else:
        from rr_heads import run
        run(name,source,int(order),args[0].split(","),args[1:],evaluate)
