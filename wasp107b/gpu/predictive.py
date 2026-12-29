"""Predict contrasts orthogonal to each set of means using only its posterior."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, logsumexp

from forecast import ROOT, read
from observations import inputs, total, matched, Observation, means
from criteria import rate

CASES = {"means":("reference_",0.),"strictMeans":("strict_",.99)}


def directions(g,c):
    ref = read("pairedMeans/fits.npz")
    weights,labels,origins = [],[],[]
    for key,(prefix,cut) in CASES.items():
        bins,cols = matched(g,cut)
        hi = Observation(np.zeros(len(c)),c,g["wave"],mask=cols)
        lo = means(g,c,bins)
        names = [t[len(prefix):-2] for t in ref if t.startswith(prefix) and t.endswith("_y")
                 and t!=prefix+"uniform_y"]
        a = ref[prefix+"uniform_y"]
        delta = np.column_stack([a-ref[prefix+k+"_y"] for k in names])
        v = np.zeros_like(delta)
        v[cols] = hi.solve(hi.observe(delta))
        v -= lo.project.T@lo.solve(lo.observe(delta))
        d = np.sqrt(np.sum(v*delta,axis=0))
        assert d.min()>1.e-5
        v /= d
        np.testing.assert_allclose(np.diag(v.T@c@v),1.,atol=1.e-8)
        np.testing.assert_allclose(lo.project@(c@v),0.,atol=1.e-7)
        weights.extend(v.T)
        labels.extend(key+"_"+k for k in names)
        origins.extend(a@v)
    return np.array(weights),np.array(labels),np.array(origins)


def check():
    g = inputs()
    v,names,offset = directions(g,total(g,"correlated"))
    z = v@np.load(ROOT/"score/released.npy")-offset
    ref = json.loads((ROOT/"partition/comparisons.json").read_text())
    for name,t in zip(names,z):
        key,k = name.split("_")
        row = ref[CASES[key][0]+"correlated"]["contrasts"]["uniform-"+k]["additional"]
        np.testing.assert_allclose(t,row["z"]-.5*row["d"],atol=1.e-6)
    return dict(zip(names,z))


def forecast(f,key,where,obs,cov,floor,seed):
    i = list(f["labels"]).index(key)
    keep = np.min(f["points"][:,f["gas"]],axis=1)>=floor
    logw = f["log_weights"][keep,i]
    w = np.exp(logw-logsumexp(logw))
    p = f["marks"][keep][:,where]
    mean = w@p
    sd = np.sqrt(1.+w@(p-mean)**2)
    z = (obs-mean)/sd
    lower = w@ndtr(obs-p)
    upper = w@ndtr(p-obs)
    # Use a common posterior state and a common correlated error per draw.
    r = np.random.default_rng(seed)
    e,u = np.linalg.eigh(cov)
    assert min(e)>-1.e-7
    basis = u*np.sqrt(np.maximum(e,0.))
    peaks = []
    for _ in range(25):
        sim = p[r.choice(len(p),10000,p=w)]+r.normal(size=(10000,len(e)))@basis.T
        peaks.append(np.max(abs(sim-mean)/sd,axis=1))
    peak = np.concatenate(peaks)
    names = [s.split("_",1)[1] for s in f["directions"][where]]
    terms = {k:dict(data=y,prediction=m,sd=s,z=t,lower=a,upper=b,max_tail=rate(peak>=abs(t)))
             for k,y,m,s,t,a,b in zip(names,obs,mean,sd,z,lower,upper)}
    return dict(ess=1./(w@w),critical95=np.quantile(peak,.95),terms=terms)


def run(jobs):
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    v,names,offset = directions(g,c)
    obs = v@np.load(ROOT/"score/released.npy")-offset
    check()
    result,metrics = {},{}
    for i,job in enumerate(jobs):
        f = read(job+"/posterior.npz")
        np.testing.assert_array_equal(f["directions"],names)
        rows = result[job] = {}
        for j,key in enumerate(CASES):
            k = np.char.startswith(names,key+"_")
            for floor in (-12,-9):
                label = key+str(floor)
                seed = 1076550+i*10+2*j+int(floor==-9)
                d = forecast(f,key,k,obs[k],v[k]@c@v[k].T,floor,seed)
                rows[label] = d
                peak = max(d["terms"],key=lambda k:abs(d["terms"][k]["z"]))
                q = d["terms"][peak]
                print(job,label,round(d["ess"]),peak,round(q["z"],3),round(q["max_tail"]["estimate"],5),flush=True)
                metrics[job+"_"+label] = dict(value=q["max_tail"]["estimate"],unit="tail probability")
    out.with_name("predictive.json").write_text(json.dumps(result,indent=2))
    out.write_text(json.dumps(dict(summary="Conditional posterior predictive checks with the same simulated contrasts across directions. Exploratory.",metrics=metrics)))


if __name__=="__main__":
    run(sys.argv[1:])
