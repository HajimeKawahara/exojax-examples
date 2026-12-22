"""Test K-band proposals at two old CRIRES settings on the native columns."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from crires_fit import BLAZE,POLY,grid
from crires_seed import C,E,SITES,X
from paired_science import compare,contrast
from r22_joint import NAMES
from rr_science import fit,test

HEAD = ["lab","mix","small","short","pressure","column","width","spin","blur","far",
        "low_ch4","switch","strict","restore","joint"]
RED = ["lab","mix","pressure","low_ch4","switch","far","band","opposite",
       "branch","lower","weaken","sharpen","co_weak","co_sharp","strict","restore",
       "minor","old_minor","joint","far_joint"]
SAMPLES = {2.29338:HEAD,2.29393:HEAD,2.303749:NAMES,
           2.32248:NAMES+["torch","drop","half","insert","second","bt2","far","far_move","joint"],
           2.32392:RED,2.34201:RED,2.34465:RED}


def bank(c):
    d = dict(np.load(f"data/condRZ_{c}.npz"))
    for tag,labels in [("condFree","mix small short"),("waterBand77","far band opposite far_move"),
                       ("r22Disk","torch drop half insert second bt2"),("btDisk","lower branch"),
                       ("fullHybrid77","strict restore minor old_minor joint far_joint")]:
        z = np.load(f"data/{tag}_{c}.npz")
        for k in ("flux","grid"):
            np.testing.assert_allclose(z[k],d[k],rtol=0.,atol=1.e-9)
        d.update({k:z[k] for k in labels.split()})
    return d


def coefficients(d):
    # Allow for velocity changes over the orbit. Fix the spatial identity
    # using the successful pilot test and never choose it on a target line.
    a = d[d.candidate==np.where(d.trace==0,"B","A")].copy()
    a["match"] = a.cost==d.groupby("key").cost.transform("min").loc[a.index]
    return a[a.success&(a.bounds==0)].set_index("key")


def model(d,star,r,cal,sky,profile):
    w,psf,e,narrow = d
    v = cal.loc[r.key]
    corr = v[["shift","slope","curve","cubic"]].to_numpy(float)
    power = v.R
    if profile=="common":
        g = cal[(cal.setup==r.setup)&(cal.chip==r.chip)]
        corr[1:] = g[["slope","curve","cubic"]].median().values
        power = g.R.median()
    elif profile=="fixed":
        power = 100000.
    u = C*np.log(w)+POLY@corr
    assert (np.diff(u)>0.).all()
    flux = narrow if profile=="aperture" else psf
    scale = np.exp(v.odd*BLAZE[:,-1])
    good = (X>=12)&(X<=1010)
    spec = np.exp(u/C),None,None,np.where(good,flux/scale,np.nan),(e/scale)**2
    s = dict(star)
    template = s.pop("grid"),s.pop("flux"),s
    degree = 2 if profile=="quadratic" else 4
    return fit(spec,r.bvc,v.rv,grid(sky,u),template,SITES,power,degree=degree,guard=130.)


def run(name,source,calibration,profile):
    data = np.load(f"data/{source}.npz")
    log = pd.read_csv(E/(source+".csv"))
    cal = coefficients(pd.read_csv(E/(calibration+".csv")))
    log = log[log.key.isin(cal.index)]
    stars = {c:bank(c) for c in "AB"}
    sky = dict(np.load("data/classicSky.npz"))
    rows,fits,profiles = [],[],[]
    for (num,nod,chip),group in log.groupby(["pair","nod","chip"]):
        a = group.iloc[0]
        targets = [s for s in SAMPLES if a.start<=s*np.exp((18.-a.bvc)/C)<=a.end]
        if not targets:
            continue
        paired = {}
        meta = dict(visit=a.visit,pair=num,nod=nod,chip=chip)
        for r in group.itertuples():
            c = cal.loc[r.key,"candidate"]
            d = model(data[r.key],stars[c],r,cal,sky,profile)
            paired[c] = d
            key = dict(**meta,component=c)
            fits.append(dict(**key,key=r.key,match=cal.loc[r.key,"match"],**d["info"]))
            for t in targets:
                p,items = test(d,key,t,SAMPLES[t])
                save = {"v","tr","raw","error","base","residual","target",*key,*SAMPLES[t][:2]}
                if profile=="native":
                    profiles.append(p[[k for k in p if k in save]])
                for q in items:
                    if q["cut"]<=.85 and q.get("scale")==1. and q["central"]>=2:
                        rows.append(dict(**key,target=t,cut=q["cut"],n=q["pixels"],core=q["central"],
                                  residual=q["obs"],proposal=q["proposal"],q=q["q"],gain=q["projected"],
                                  change=q["change"],fixed=q["fixed"]))
        if len(paired)==2:
            for t in targets:
                labels = SAMPLES[t]
                ratio = contrast(paired["A"],paired["B"],labels)
                for q in compare(ratio,t,labels,dict(**meta,component="ratio")):
                    if q["radius"]==50. and q["cut"]>=.65:
                        rows.append(q)
        print(num,nod,chip,len(rows),flush=True)
    results = dict(scores=pd.DataFrame(rows),fits=pd.DataFrame(fits))
    if profiles:
        results["profiles"] = pd.concat(profiles)
    for k,b in results.items():
        b.to_csv(f"{name}_{k}.csv",index=False,float_format="%.9g")


if __name__=="__main__":
    run(*sys.argv[1:])
