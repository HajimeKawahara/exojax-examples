"""Search overlapping wavelengths for common and differential residuals."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from orthramp import factorize

from criteria import rate
from detector import sample
from diagnose import profile, joint_check
from family import observation
from noise_scores import windows
from passbands import arrays, layout, U
from planet import manifest
from solve import contamination
from trial import digest

PAIRS = (("F322W2","SOSS","short",2.45,2.78,2.45,2.57),
         ("F322W2","G395H","mid",2.89,3.71,3.17,3.23),
         ("F444W","G395H","mid",3.95,5.04,4.01,4.07))


@lru_cache
def response(key,band,lo,hi):
    # A unit top hat integrates to the corresponding difference of
    # cumulative response weights. Verify one against direct sampling.
    ip = manifest("uIP","ip")
    path = Path(ip["folder"])/(band+key+".npz")
    assert digest(path)==ip["files"][band][key]
    book = manifest("u"+band.capitalize()+"Grid","grid")
    wave = 1.e4/np.geomspace(*book["limits"],book["nx"])
    with np.load(path) as f:
        start,weight = f["start"],f["weights"]
        ix = np.searchsorted(layout()[0][key],f["ix"])
    prefix = np.pad(weight.cumsum(1),((0,0),(1,0)))
    def edge(values):
        top = np.searchsorted(-wave,-np.array(values))
        return prefix[np.arange(len(ix))[:,None],np.clip(top-start[:,None],0,weight.shape[1])]
    part = edge(lo)-edge(hi)
    ref = sample(start,weight,((wave>lo[0])&(wave<=hi[0])).astype(float))
    np.testing.assert_allclose(part[:,0],ref,atol=1.e-11)
    h = np.zeros((len(layout()[0][key]),len(lo)))
    h[ix] = part
    return h


def scan(obs,z,u,p):
    color = contamination(np.array(p),3400)
    op = factorize(u,noise_std=np.ones(len(z)))
    vectors,labels,results,example = [],[],[],[]
    for a,b,band,start,stop,target,end in PAIRS:
        edges = arrays()[-1][a][0]
        boxes = [(i,j) for d in (1,2,3,4,6,8) for i in range(edges.shape[1]-d+1)
                 if edges[0,i]>=start-1.e-8 and edges[1,j:=i+d-1]<=stop+1.e-8]
        lo,hi = zip(*[(edges[0,i],edges[1,j]) for i,j in boxes])
        nearest = (abs(np.asarray(lo)-target)+abs(np.asarray(hi)-end)).argmin()
        example.append(len(labels)+int(nearest))
        labels.extend(zip([a+"+"+b]*len(lo),lo,hi))
        def design(k):
            v = obs.obs[k]
            name = "Sing" if k=="G395H" and len(obs.ix[k])==len(layout()[0]["Sing"]) else k
            h = response(name,band,lo,hi)*color[obs.ix[k],None]
            d = np.zeros((len(z),len(lo)))
            d[obs.rows[k]] = v.white(v.observe(h))
            return np.asarray(op.apply(d))
        x,y = design(a),design(b)
        common = x+y
        separate = x-common*((common*x).sum(0)/(common**2).sum(0))
        pair = np.stack([common,separate],axis=2)
        sd = 1./np.linalg.norm(pair,axis=0)
        unit = pair*sd
        score = np.einsum("i,ijk->jk",z,unit)
        np.testing.assert_allclose((unit[:,:,0]*unit[:,:,1]).sum(0),0.,atol=1.e-8)
        # Direct GLS in the original pair at each earlier location.
        j = nearest
        beta = np.linalg.lstsq(np.c_[x[:,j],y[:,j]],np.asarray(op.apply(z)),rcond=None)[0]
        np.testing.assert_allclose(beta[0]-beta[1],score[j,1]*sd[j,1],atol=1.e-6)
        vectors.append(unit)
        results.extend(zip(score,sd))

    rng = np.random.default_rng(710763)
    axes = jnp.array(np.concatenate(vectors,axis=1).reshape(len(z),-1).T)
    maxima = np.concatenate([np.asarray(jnp.max(abs(axes@jnp.array(rng.normal(size=(len(z),1000)))),axis=0))
                             for _ in range(50)])
    def row(i):
        k,lo,hi = labels[i]
        stat,sd = results[i]
        return dict(pair=k,lo=lo,hi=hi,z=stat.tolist(),ppm=(stat*sd).tolist(),sd=sd.tolist(),
                    family=[rate(maxima>=abs(t)) for t in stat])
    peak = np.argmax(abs(np.array([r[0] for r in results])),axis=0)
    return dict(intervals=len(results),q95=np.quantile(maxima,.95),
                examples=[row(i) for i in example],peaks=[row(i) for i in peak])


def run(*cases):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    data = {}
    for case in cases:
        job,view,tag = case.split("/")
        obs = observation(view)
        d,t,s = profile(job,view+tag,obs)
        _,z,u,_,_ = joint_check.basis(d,t,view+tag)
        single = windows(obs,z,u,combine=True)
        paired = scan(obs,z,u,s["p"])
        data[case] = dict(windows=single,agreement=paired)
        print(case,single["tail"]["estimate"],[p["z"] for p in paired["peaks"]],flush=True)
        out.with_name("agreement.json").write_text(json.dumps(data))
    out.write_text(json.dumps(dict(summary="Four-visit peak sum and shared versus differential depth tests in three overlaps. Exploratory Gaussian calibration.")))


if __name__=="__main__":
    run(*sys.argv[1:])
