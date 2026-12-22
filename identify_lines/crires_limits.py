"""Evaluate competing CO and water changes from the projected CRIRES spectra."""

from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")
BLUE = "lab rate revised rev_lab/revised"
RED = "lab rate revised far"
LINK = "linked linked/remove linked/network torch/second"
TEST = {2.29338:BLUE,2.29393:BLUE,2.303749:LINK,
        2.32248:RED+" "+LINK+" far_move/far o17 o17_lab/o17",
        2.32392:RED+" o17 o17_lab/o17",
        2.34201:"far band weak hitran ucl far_joint/joint strict/restore minor/old_minor o17",
        2.34465:"far band far_joint/joint c13_lab extra13 remove13 o17 o18"}
# Native controls already include finite changes in CO width and in the
# abundances of methane, ammonia, sulfide and 13CO.
GAS = "switch column pressure spin blur co_weak co_sharp".split()
UNBOUNDED = GAS+"width no_ch4 no_h2s no_nh3".split()


def read(name):
    meta = pd.read_csv(E/(name+"_meta.csv"))
    z = np.load("data/"+name+"_normal.npz")
    labels,packed,core = z["labels"],z["packed"],z["core"]
    n = len(labels)
    g = np.zeros((len(meta),n,n))
    i,j = np.triu_indices(n)
    g[:,i,j] = g[:,j,i] = packed
    assert np.isfinite(g).all() and not meta.duplicated(["key","target","cut"]).any()
    return meta,g,core,list(labels)


def residualize(g,columns,finite):
    if not columns:
        return g
    x = g[:,:,columns]
    gram = x[:,columns,:]
    if finite:
        inv = np.linalg.inv(gram+np.eye(len(columns)))
    else:
        # Drop directions with negligible norm or near-linear dependence.
        norm = np.sqrt(np.maximum(0.,gram.diagonal(axis1=1,axis2=2)))
        weight = np.divide(1.,norm,out=np.zeros_like(norm),where=norm>1.e-5)
        factors = weight[:,:,None]*weight[:,None,:]
        inv = np.linalg.pinv(gram*factors,hermitian=True,rcond=1.e-7)*factors
    return g-x@inv@x.transpose(0,2,1)


def tests(source):
    d,gram,core,labels = read(source)
    for t,m in d.groupby("target"):
        g = gram[m.index]
        controls = dict(native=[],finite=GAS,gas=UNBOUNDED)
        other = UNBOUNDED+["all_water","cool"]
        if t in (2.32248,2.303749):
            other += ["weaken","sharpen","lab"]
            controls["intensity"] = other+["remove"]
        elif t==2.34201:
            controls["intensity"] = other+["weak"]
            controls["position"] = other+["weak","shift_line"]
        else:
            other += ["weaken","sharpen"]
        controls["shape"] = other
        for name,nuisance in controls.items():
            a = residualize(g,[labels.index(x) for x in nuisance],name=="finite")
            for probe in TEST[t].split():
                y,_,x = probe.partition("/")
                if y in nuisance or x in nuisance:
                    continue
                j = labels.index(y)
                k = labels.index(x) if x else j
                def gain(i):
                    return 2*a[:,0,i]-a[:,i,i]
                def response(h):
                    return h[:,j,j]+h[:,k,k]-2*h[:,k,j] if x else h[:,j,j]
                q,ref = response(a),response(g)
                retained = np.divide(q,ref,out=np.full(len(m),np.nan),where=ref>1.e-12)
                assert np.nanmin(q)>-1.e-7 and np.max(q-ref)<1.e-7
                raw = core[m.index]
                yield m.assign(source=source,scenario=name,probe=probe,
                    gain=gain(j)-(gain(k) if x else 0.),q=q,retained=retained,
                    change=raw[:,j]-(raw[:,k] if x else 0.),obs=raw[:,0]-(raw[:,k] if x else 0.))


if __name__=="__main__":
    d = pd.concat([*tests("slopedCross"),*tests("heldCross")],ignore_index=True)
    keys = ["source","cut","component","target","scenario","probe"]
    cols = ["gain","q","retained","change","obs"]
    rows = []
    for mask,data in [("core",d),("both",d[(d.blue>=4)&(d.red>=4)])]:
        visits = data.groupby(keys+["visit"])[cols].median().reset_index()
        stats = visits.groupby(keys)[cols].median()
        stats["n"] = visits.groupby(keys).size()
        stats["wins"] = visits.gain.gt(0.).groupby([visits[k] for k in keys]).sum()
        stats["profiles"] = data.groupby(keys).size()
        rows.append(stats.assign(mask=mask).reset_index())
    table = pd.concat(rows,ignore_index=True)
    table.to_csv("crires_limits.csv",index=False,float_format="%.10g")
    print(len(d),len(table))
