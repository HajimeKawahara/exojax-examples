"""Combine the occulted band and the rest of the stellar disk in counts."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import norm

from chord import read, conditional, U, TEMPS, VARIANTS


ACTIVE = (.0125,.025,.05)
AREAS = (0.,.1,.2,.25,.5,1.)


def combined(d,area):
    return area*d[:,:,None]+(1.-area)*d[:,None,:]


def methane(h,use,disk):
    # Batched version of the CO statistic with one direction and many planets.
    configs = []
    for i,k in enumerate(("base","narrow")):
        for j,star in enumerate(disk[VARIANTS.index(k)]):
            light = star[use]
            for n,f in enumerate(ACTIVE):
                d = 1.+f*(light-1.)
                w = np.concatenate([h[:,None,None]/combined(d,r) for r in AREAS],axis=2)
                configs.append((i,j,n,f,light,np.ascontiguousarray(w.transpose(1,0,2))))

    def score(data,rows,models):
        for i,j,n,f,light,w in configs:
            y = np.split(models[:,i,use,:],2,axis=2)[j]
            num = (1.-f)*y[:,:,TEMPS.index(4400),None]+f*y*light
            z = num.transpose(2,0,1)@w
            data[rows,i,j,n] = z.reshape(8,len(rows),len(AREAS),8).transpose(1,2,0,3)
    return score


def rates(out,lookup,data):
    fixed = read("uFixedStar","fixed")
    cut = read("uReturn","return")["tests"]["all1.0"]["cutoffs"]["0.0"]
    q = TEMPS.index(4400)
    records = {}
    for job,rows in lookup.items():
        a = data[rows]
        with np.load(U/job/"draws.npz") as f:
            weights = np.exp(f["lw"])
        for i,k in enumerate(("base","narrow")):
            for file,z in (("bounds",a[:,i]),("resolved",a[:,i,1:])):
                with np.load(U/"uColorDrop"/(file+".npz")) as saved:
                    low,_,quiet = saved[job+"/"+k].T
                assert np.all(z.min((1,2,3,4,5))>=low-1.e-7)
                assert abs(z[...,q,q]-quiet[:,None,None,None]).max()<1.e-7
        risk = norm.cdf((cut["below"]-a)/cut["sd"])
        average = np.tensordot(weights.T,risk,axes=1)
        previous = fixed["results"][job]
        np.testing.assert_allclose(average[:,1,:,-1,0],np.array(previous["size"])[:,1:],
                                   atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(a[:,1,:,-1,0].min(0),np.array(previous["minimum"])[1:],atol=1.e-7)
        records[job] = dict(labels=previous["labels"],size=average.tolist(),worst=risk.max(0).tolist())
    doc = dict(results=records,temperatures=TEMPS,area=AREAS,active=ACTIVE,
               order=["posterior","base or narrow","grid","active","area","chord","rest"])
    out.with_name("rates.json").write_text(json.dumps(doc,allow_nan=False))
    return "Include the occulted band in the stellar disk for each of the five future visits. Check fixed temperature pairs at nominal and narrow response."


def run():
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    labels = read("uChordBank","cases")["labels"]
    items,w = [],[]
    for side in ("Top","Bottom"):
        source = "uCO"+side
        choices = read(source+"Time","choices")
        group = [[labels.index(k.split("/")[1]) for k in choices[s]] for s in "AB"]
        old = read(source+"Response","plans")
        new = read("uChord"+side,"plans")
        for tag in ("native","means"):
            for mode,key,job,plan in (("original",tag,source+"Response",old[tag]),
                                     ("union",tag+"_union","uChord"+side,new[tag]["union"])):
                h = np.load(U/job/"weights.npz")[key]
                w.append(h if tag=="native" else op.bins.T@h)
                items.append((side+tag+mode,group,plan,new[tag]["old"]))
    w = np.array(w)
    np.testing.assert_allclose(np.diag(w@obs.cov@w.T),1.,atol=1.e-7)
    data = dict(np.load(U/"uChordBank/light.npz"))
    records = {}
    for f in ACTIVE:
        for area in AREAS:
            scores = []
            for v in VARIANTS:
                light = data[v][1,obs.mask]
                d = 1.+f*(light[:,0]-1.)
                den = combined(d,area)
                num = (1.-f)*light[:,1:,TEMPS.index(4400),None]+f*light[:,1:]
                scores.append(np.einsum("kh,hmc,hcr->kmcr",w,num,1./den,optimize=True))
            # [response, contrast, planet, chord temperature, rest temperature]
            scores = np.stack(scores)
            row = {}
            for i,(key,(a,b),r,limit) in enumerate(items):
                def extreme(group,sign,nominal):
                    values = scores[:,i][:,group]
                    z = sign*values[:1] if nominal else sign*values
                    iv,j,c,t = np.unravel_index(z.argmax(),z.shape)
                    return dict(score=values[iv,j,c,t],planet=labels[group[j]],
                                response=VARIANTS[iv],band=TEMPS[c],rest=TEMPS[t])
                s = max(r["sd"].values())/np.sqrt(r["worst"]["n"])
                def test(nominal):
                    low,high = extreme(a,-1,nominal),extreme(b,1,nominal)
                    x,y = low["score"],high["score"]
                    if key.endswith("union"):
                        assert x>=r["min_A"]-1.e-6 and y<=r["max_B"]+1.e-6
                    elif area==0. and f==.05 and not nominal:
                        np.testing.assert_allclose([x,y],[limit[k]["witness"] for k in "AB"],atol=1.e-6)
                    return dict(A=low,B=high,size=[norm.sf((r["cut_A"]-y)/s),norm.cdf((r["cut_B"]-x)/s)])
                row[key] = dict(nominal=test(True),all=test(False))
            records[f"{f}/{area}"] = row
            print(f,area,max(max(x["all"]["size"]) for x in row.values()),flush=True)
    out.with_name("rates.json").write_text(json.dumps(records,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Include the same occulted band in the stellar disk. Enumerate active components at fixed areas and original versus revised CO cuts.")))


if __name__=="__main__":
    run()
