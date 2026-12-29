"""Collect log odds on like measurements and check every supported seed pairing."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

U = Path("work/unified")


def read(job,file):
    return json.loads((U/job/(file+".json")).read_text())


def collect(src):
    ref = read(src,"reference")
    info = read(ref["source"],"stats")
    assert info["done"] and info["usable"] and info["model"]==ref["model"]
    rows = {}
    def add(key,z,ess,peak,sd):
        a = np.array([z,ess,peak,sd])
        assert np.isfinite(a).all() and ess>=.99999 and 0<peak<=1 and sd>=0
        if key in rows:
            np.testing.assert_allclose(a,rows[key],atol=1.e-6,rtol=1.e-6)
            assert abs(z-rows[key][0])<1.e-6
        else:
            rows[key] = a

    # A restricted evidence uses the new prior volume and the same selection.
    from gas_odds import conditions
    from reference import estimate,summarize
    with np.load(U/src/"draws.npz") as f:
        p,pi = f["p"],f["pi"][f["take"]]
        m = f["lw"]+ref["log_z"]
    for label,mask,adjust in conditions(ref["model"],p,individual=True):
        assert np.any(mask)
        kept = pi[mask]
        logm,cov = estimate(m[mask]+adjust+np.log(kept[:,None]),kept)
        t = summarize(logm)
        prefix = "" if label=="base" else label.replace("-","")+"/"
        for i,k in enumerate(ref["labels"]):
            add(prefix+k,t.log_z[i],t.ess[i],t.peak[i],np.sqrt(cov[i,i]))
    name = src[:-3]
    code = name[1:].removeprefix("Gas")
    for i,k in enumerate(ref["labels"]):
        add(k,*[ref[t][i] for t in ("log_z","ess","peak","error")])
    for k,d in read("uNoise"+code,"estimates")["entries"][src]["results"].items():
        add(k,d["log_z"],d["ess"],d["peak"],d["sd"])
    views = read(name+"Views","views")
    assert views["source"]==src
    for law,data in views["results"].items():
        for k,d in data.items():
            add(law+"-"+k,d["z"],d["ess"],d["peak"],d["sd"])
    for mode in ("Phase","MatrixRetry" if src=="uCS2ARef" else "Matrix"):
        for k,m in read(name+mode,"origins").items():
            for law,d in m.items():
                if law=="channels":
                    continue
                add(law+"-"+("means" if k=="published_edges" else k),
                    d["log_z"],d["ess"],d["peak"],d["sd"])
    q, = read("uPaired"+code,"paired")
    assert q["source"]==src
    for k,d in q["results"].items():
        for i,law in enumerate(("Edge","Transfer","Quoted")):
            key = {"EEE":"means","full":"sing"}.get(k,"paired/"+k)
            add(law+"-"+key,*[d[t][i] for t in ("log_z","ess","peak","sd")])
    if ref["model"] in ("gas","noCS2"):
        for k,d in read(name+"Forecast","predictions").items():
            add(k,d["log_train"],d["ess"][1],d["peak"][1],d["selection_sd"][1])
    print(src,len(rows),"likelihoods",flush=True)
    return ref["model"],info["seed"],rows


def rows(data):
    for key in data:
        law,name = key.split("-",1)
        yield key,""
        if name in ("means","full") or name.endswith("_published_edges"):
            continue
        if name in ("four","six","both","previous","red11","red12"):
            yield law+("-full" if name.startswith("red") else "-native"),key
        elif name.endswith("_native"):
            yield key,key.removesuffix("native")+"published_edges"
        elif name.startswith(("shift","width")) or name=="weighted":
            yield key,law+"-means"
            yield law+"-native",key
        elif name.startswith("paired/") or name=="sing":
            yield key,law+"-means"
            if name=="sing" and law+"-paired/SSS" in data:
                yield key,law+"-paired/SSS"
        elif "/remove_" in name:
            yield law+"-native",key
        else:
            yield key,law+"-means"


def supported(a):
    return a[1]>=100 and a[2]<.1 and a[3]<.1


def summary(group,key,base):
    valid = [i for i,d in enumerate(group.values()) if
             supported(d[key]) and (not base or supported(d[base]))]
    a = np.array([[d[key][0],d[base][0] if base else 0.] for d in group.values()]).reshape(-1,2)
    delta = a[:,0]-a[:,1]
    if not valid:
        return valid,delta,None
    pool = logsumexp(a[valid],axis=0)-np.log(len(valid))
    return valid,delta,pool[0]-pool[1]


def compare(full,other,views=None):
    for key,base in (rows(next(iter(other.values()))) if views is None else views):
        i,a,x = summary(full,key,base)
        j,b,y = summary(other,key,base)
        d = dict(view=key,relative_to=base,full=" ".join(list(full)[n] for n in i),
                 omission=" ".join(list(other)[n] for n in j),pair_range=None,
                 low=None,high=None,pooled=None,first_two=None,stable=False)
        if i and j:
            cross = a[i,None]-b[None,j]
            d.update(pair_range=np.ptp(cross),low=cross.min(),high=cross.max(),pooled=x-y)
            if min(len(i),len(j))>=2:
                d.update(first_two=abs(cross[0,0]-cross[1,1]),stable=np.ptp(cross)<.5)
        yield d


def run(*sources):
    out = Path(os.environ["MCEG_RESULT"])
    groups,details,seeds = {},[],set()
    for src in sources:
        model,seed,data = collect(src)
        assert seed not in seeds
        seeds.add(seed)
        group = groups.setdefault(model,{})
        assert not group or data.keys()==next(iter(group.values())).keys()
        group[src] = data
        for k,(z,n,m,s) in data.items():
            details.append(dict(source=src,model=model,view=k,log_z=z,ess=n,peak=m,sd=s,
                                supported=supported(data[k])))
    gas = groups.pop("gas")
    if not groups:
        groups["self"] = gas
    result = [dict(model=k,**record) for k,v in groups.items() for record in compare(gas,v)]
    if "self" in groups:
        assert all(abs(d["pooled"] or 0.)<1.e-10 for d in result)
    for name,table in (("integrals",details),("comparisons",result)):
        with out.with_name(name+".csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    out.write_text(json.dumps(dict(summary="Like-for-like log odds and increments from "+str(len(sources))+
        " reference calculations. Exclude self checks and unsupported estimates from inference.")))


if __name__=="__main__":
    run(*sys.argv[1:])
