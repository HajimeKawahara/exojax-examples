"""Location and width search for a camera deviation overlapping line structure."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag

from detail import conditional, U, layout
from errors import law
from passbands import Sample
from camera_terms import SCALES, camera as alternate


def tests(obs,rule,variant):
    filt = np.load(U/"uLineMasks/filters.npz")
    names = filt["gases"]
    w = filt["w"].reshape(-1,len(names),len(obs.data))
    groups = layout()[0]
    camera = {}
    def covariance(k,w,s):
        if rule in SCALES:
            return alternate(w,s,rule) if k=='F322W2' else law(k,w,s,'Mix')
        return law(k,w,s,rule)
    for key in ("F322W2","F444W"):
        sample = Sample(level="none",camera=variant if key=="F322W2" else "",subset=[key],
                        covariance=covariance)
        camera[key] = sample.obs[key],sample.ix[key]
    assert len(filt["regions"][1:-4])==56
    area,index,labels,sky,lines = [],[],[],[],[]
    offsets = {"F322W2":0,"F444W":len(camera["F322W2"][0].wave)}
    length = sum(len(v.wave) for v,_ in camera.values())
    for i,tag in enumerate(filt["regions"][1:-4],1):
        center = float(tag)+.02
        for j,gas in enumerate(names):
            f = filt["power"][i,j]
            if f>.99:
                continue
            row = (w[0,j]-np.sqrt(f)*w[i,j])/np.sqrt(1.-f)
            np.testing.assert_allclose(row@obs.cov@w[i,j],0.,atol=1.e-7)
            np.testing.assert_allclose(w[0,j],np.sqrt(f)*w[i,j]+np.sqrt(1.-f)*row)
            lines.append(row)
            for key,(v,_) in camera.items():
                if not v.wave[0]<=center<=v.wave[-1]:
                    continue
                for n in (2,4,8):
                    candidates = np.lib.stride_tricks.sliding_window_view(v.wave,n)
                    nearest = np.argmin(abs(candidates.mean(1)-center))
                    for t in range(nearest-1,nearest+2):
                        if not 0<=t<len(candidates):
                            continue
                        a = (key,n,t)
                        if a not in area:
                            x = np.zeros(length)
                            start = offsets[key]+t
                            x[start:start+n] = 1.
                            area.append(a)
                            sky.append(x)
                        index.append((len(lines)-1,area.index(a)))
                        labels.append([tag,gas,key,n,float(v.wave[t]),float(v.wave[t+n-1])])
    l = np.array(lines)
    a = np.array(sky)
    b = block_diag(*(v.L for v,_ in camera.values()))
    z = np.linalg.solve(b,a.T)
    z /= np.linalg.norm(z,axis=0)
    cam = np.linalg.solve(b.T,z).T
    c = l@obs.cov@l.T
    np.testing.assert_allclose(np.diag(c),1.,atol=1.e-7)
    np.testing.assert_allclose(np.linalg.norm(cam@b,axis=1),1.,atol=1.e-8)
    eig,r = np.linalg.eigh(c)
    assert eig.min()>-1.e-8
    return dict(native=l,cam=cam,root=(r*np.sqrt(np.maximum(eig,0.))).T,external=z,
        locations=np.array(index),labels=labels,columns=groups["G395H"][obs.mask],
        ix=np.concatenate([ix for _,ix in camera.values()]),
        data=np.concatenate([v.data for v,_ in camera.values()]))


def combine(a,b,loc):
    x,y = a[...,loc[:,0]],b[...,loc[:,1]]
    return np.minimum(abs(x),abs(y)),(abs(x)+abs(y))/np.sqrt(2.)


def simulate(test,seed,n=120000):
    rng = np.random.default_rng(seed)
    r,c = test["root"],test["external"]
    out = []
    for _ in range(n//1000):
        x = rng.normal(size=(1000,len(r)))@r
        y = rng.normal(size=(1000,len(c)))@c
        out.append([m.max(1) for m in combine(x,y,test["locations"])])
    return np.sort(np.concatenate(out,axis=1),axis=1)


def evaluate(f,obs,sim,y):
    a = f["native"]@(obs.data-y[f["columns"]])
    b = f["cam"]@(f["data"]-y[f["ix"]])
    ix = f["locations"]
    result = {}
    for name,x,s in zip(("both","sum"),combine(a,b,ix),sim,strict=True):
        def report(i):
            j,k = ix[i]
            tail = (len(s)+1-np.searchsorted(s,x[i]))/(1.+len(s))
            return dict(point=f["labels"][i],native=a[j],camera=b[k],stat=x[i],tail=tail)
        v = [i for i,(tag,gas,band,n,lo,hi) in enumerate(f["labels"])
             if tag=="3.19" and gas=="CH4" and n==4 and lo>=3.17 and hi<=3.23]
        assert len(v)==1
        result[name] = dict(maximum=report(np.argmax(x)),selected=report(v[0]))
    return result


def run(*items):
    dest = Path(os.environ["MCEG_RESULT"])
    obs,_ = conditional()
    records = {}
    rules = ("Mix","Transfer")
    if items[0].startswith("laws="):
        rules = items[0][5:].split(",")
        items = items[1:]
    for rule in rules:
        chosen = {}
        for src in items:
            d = json.loads((U/src/"scores.json").read_text())
            with np.load(U/src/"fits.npz") as archive:
                for name in archive.files:
                    if name.startswith(tuple("noise"+s+"-full" for s in (rule,"Mix" if rule in SCALES else rule))) and name.endswith("_best"):
                        key = str(archive[name])
                        if d[key]["status"]>0 and d[key]["optimality"]<5.:
                            chosen[src+"/"+key] = archive[key+"_y"]
        assert chosen
        for variant in ("","Pegasus","tshirt"):
            tag = rule+variant
            f = tests(obs,rule,variant)
            sim = simulate(f,93492)
            note = dict(n=len(f["locations"]),seed=93492,repeats=sim.shape[1],
                        quantile=np.quantile(sim,.95,axis=1).tolist())
            note["models"] = {k:evaluate(f,obs,sim,y) for k,y in chosen.items()}
            records[tag] = note
            print(tag,note["n"],note["quantile"],len(chosen),flush=True)
    dest.with_name("overlap.json").write_text(json.dumps(records))
    dest.write_text(json.dumps(dict(summary="Pairings of independent camera and G395H residuals scanned over wavelength, width, offsets and four line patterns. Gaussian checks at fixed spectra.")))


if __name__=="__main__":
    run(*sys.argv[1:])
