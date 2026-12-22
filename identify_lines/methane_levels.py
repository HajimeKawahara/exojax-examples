"""Transfer methane level groups through the full-opacity control atmosphere."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from blends import methane
from exojax.utils.information import orthramp
from model import Order
from source_library import depth,sulfur_table
from telluric import VMR,column_templates,parameters
from trace_fit import fit,install,site,trace
from trace_opacity import absorption

E = Path("mceg/evidence")
LOWER = {733933:"J8",1145804:"J10"}


def match():
    h = methane()
    h = h[(h.iso==1)&h.El.between(375.,577.)&h.wav.between(4199.,4701.)]
    d = pd.read_csv(E/"CH4_lower_lines.csv")
    assert set(d.l)==LOWER.keys()
    for i,r in d.iterrows():
        candidates = h[(abs(h.El-r.el)<.01)&(abs(h.wav-r.nu)<.015)]
        if len(candidates)==1:
            q = candidates.iloc[0]
            d.loc[i,["hit","hit_A"]] = q.wav,q.A
    d["ratio"] = d.hit_A/d.A
    return d


def edits(o,d,amount,total):
    def group(table):
        return amount*1.e-6*absorption(o,"CH4",table)
    delta = {}
    for l,key in LOWER.items():
        lines = d[d.l==l]
        if not lines.nu.between(o.grid[0]-8,o.grid[-1]+8).any():
            continue
        layer = group(lines)
        kept = np.minimum(layer,total)
        assert abs(o.response(-kept)-o.response(-layer)).max()<.0001
        delta[key] = kept
    delta["pair"] = np.minimum(sum(delta.values()),total)
    modes = {}
    for key,part in delta.items():
        modes["drop_"+key] = o.response(-part)
        modes["twice_"+key] = o.response(part)
        modes["slope_"+key] = 5*(o.response(.1*part)-o.response(-.1*part))
    new = d.assign(nu=d.hit.fillna(d.nu),A=d.hit_A.fillna(d.A))
    difference = group(new)-group(d)
    modes["hit"] = o.response(np.maximum(difference,-total))
    modes["drop_gas"] = o.response(-total)
    return modes


def controls(o,parts,g):
    whiten = o.whiten(o.keep)
    common = np.column_stack([o.jac]+[o.response(.1*a) for a in parts])
    templates = np.column_stack(list(g.values()))
    for label,y in [("atlas",o.ref),("transfer",o.direct)]:
        a = orthramp(whiten(o.y-y),whiten(common),whiten(templates),np.ones(o.keep.sum()))
        for i,name in enumerate(g):
            yield dict(reference=label,proposal=name,q=float(a["q"][i]),score=float(a["score"][i]))


if __name__=="__main__":
    tag,m = sys.argv[1:]
    m = int(m)
    d = match()
    targets = pd.read_csv(E/"open.csv").query("order==@m").target.to_list()
    if m==77:
        targets.append(2.29393)
    if m==82:
        targets.append(2.18466)
    bvc = np.load("data/native.npz")["bvc"]
    params = [parameters(n,np.load("data/hitran/standard_atmosphere.npz")) for n in VMR]
    sky = {t:column_templates(t,params) for t in targets}
    sulfur = sulfur_table(m)
    hidden = np.r_[pd.read_csv("anchors.csv").target,1.6264,2.0574958,2.0781117,2.0720831,1.7407658]
    prior = np.array([20.,20.,2.])
    rows,checks = [],[]
    for c in "AB":
        o = Order(c,m,hidden)
        gases = [depth(o,sulfur),trace(o,"MMfull")["full"],trace(o,"NHfull")["full"]]
        x = fit(o,gases,o.keep,prior,np.array([45.,400.,75.]))
        parts = install(o,x,gases,prior)
        ch4 = prior[1]*np.exp(x[8])
        g = edits(o,d,ch4,parts[1])
        for r in controls(o,parts,g):
            checks.append(dict(order=m,component=c,ch4=ch4,**r))
        for t in targets:
            _,a = site(o,t,g,sky[t],bvc)
            rows.extend(a)
        print(m,c,ch4,flush=True)
    pd.concat(rows).to_csv(tag+"_scores.csv",index=False,float_format="%.11g")
    pd.DataFrame(checks).to_csv(tag+"_controls.csv",index=False,float_format="%.11g")
    if m==78:
        d.to_csv("methane_pairs.csv",index=False,float_format="%.12g")
