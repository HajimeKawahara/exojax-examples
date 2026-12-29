"""Conditional detail between CO profiles after removing abundance responses."""
import csv
from itertools import combinations, product
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize

from methane_masks import labels, spectra, U, conditional, Conditional
from orthogonal import clean

STEPS = (.001,.01,.15)


def shifts(p):
    mask = labels()
    points = [(p,mask["full"]),(p,mask["CO"])]
    for h,side in product(STEPS,(1,-1)):
        q = p.copy()
        q[5] += side*h
        points.append((q,mask["full"]))
    return points


def groups():
    profiles,pairs = {},{}
    modes = ("means","MIRI-means","gap-means","peak-means","native","sing")
    order = ("upper","deep","uniform")
    for mode,knee in product(modes,(False,True)):
        job = "uJointMIRI" if mode=="MIRI-means" else "uJointViews"
        group = {}
        for side in order:
            name = ("CO-"+side+"-4-30") if side!="uniform" else ""
            if knee:
                name = (name+"~" if name else "")+"CS2-deep-4-300"
            name = name or "base"
            key = job+"/noiseThree-"+mode+name+"_510"
            profiles[key] = name
            group[side] = key
        for a,b in combinations(order,2):
            pairs[f"{mode}/{int(knee)}/{a}-{b}"] = (group[a],group[b])
    for g in json.loads((U/"uMethaneSeparation/windows.json").read_text())["names"]:
        a,b = g.split(",")
        if "CO-upper" in b and "CO-upper" not in a:
            pairs["mixed/"+a[-3:]+"/weak-omitted"] = (a,b)
            for k in a,b:
                profiles[k] = k.split("-full")[1].split("@")[0]
    assert (len(profiles),len(pairs))==(40,38)
    return profiles,pairs


def score(delta,residual,design):
    if design is not None:
        x = design/np.linalg.norm(design,axis=0)
        op = factorize(x,noise_std=np.ones(len(x)))
        v = np.asarray(op.apply(delta))
        np.testing.assert_allclose(x.T@v,0.,atol=1.e-8)
        np.testing.assert_allclose(v@delta,v@v,atol=1.e-8)
    else:
        v = delta
    return [v@v,v@residual]


def trained(jobs):
    """Keep the lowest training cost for each profile and opacity setting."""
    rows = {}
    for job in jobs.split(","):
        fits = json.loads((U/job/"scores.json").read_text())
        with np.load(U/job/"fits.npz") as f:
            for key,row in fits.items():
                if key not in rows or row["cost"]<rows[key][0]:
                    rows[key] = row["cost"],f[key+"_y"]
    assert len(rows)==72
    return {"uJointViews/"+k[:-2]+"_510":np.stack(
            [rows[k[:-1]+str(i)][1] for i in range(9)])
            for k in rows if k.endswith("_0")}

def measure(job,out):
    spectra0 = dict(np.load(U/job/"spectra.npz"))
    profiles,pairs = groups()
    assert profiles.keys()==spectra0.keys()
    obs,op = conditional()
    w = clean(obs,op)[1]
    gas,cal = obs.cov@w[:8].T,obs.cov@w[11:].T
    mask = (obs.wave>=4.50)&(obs.wave<=5.)
    part = Conditional(obs.cov,op.bins,mask)
    table = []
    for area,t in (("detail",op.T),("band",part.T)):
        c,g = t@cal,t@gas
        y = t@obs.data
        model = {k:t@p[:,obs.mask].T for k,p in spectra0.items()}
        for key,(a,b) in pairs.items():
            l,r = model[a],model[b]
            d = l[:,0]-r[:,0]
            e = y-.5*(l[:,0]+r[:,0])
            raw = score(d,e,None)
            result = dict(test=key,area=area,raw=raw,
                          calibrated=score(d,e,c),lines=score(d,e,np.c_[c,g]),
                          reference=score(d,e,np.c_[c,g[:,2]]),
                          off=score(l[:,1]-r[:,1],y-.5*(l[:,1]+r[:,1]),c))
            if area=="detail":
                m,n = (spectra0[k][0,obs.mask] for k in (a,b))
                v = op.log_ratio(obs.data,m,n)
                np.testing.assert_allclose(v[1],raw[1],atol=1.e-7)
                result["means"] = [np.linalg.norm(op.bin_operator@(m-n))**2,v[0]]
            for i,h in enumerate(STEPS):
                j = 2*i+2
                x,z = ((v[:,j]-v[:,j+1])/(2*h) for v in (l,r))
                for name,a0 in (("common",x-z),("relative",x+z),("both",np.c_[x,z])):
                    result[name+str(h)] = score(d,e,np.c_[c,a0])
                assert result["both"+str(h)][0]<=result["common"+str(h)][0]+1.e-8
            table.append(result)
    with out.with_name("contrasts.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample","area","removed","distance2","log_ratio"])
        for r in table:
            key,area = r.pop("test"),r.pop("area")
            w.writerows([key,area,name,*vals] for name,vals in r.items())
    return "Conditional Gaussian contrasts after linear response removal. A positive log ratio favors the first atmosphere."


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    if sys.argv[1]=="measure":
        message = measure(sys.argv[2],dest)
    else:
        message = spectra(dest,*sys.argv[1:],groups()[0],shifts)
    dest.write_text(json.dumps(dict(summary=message)))
