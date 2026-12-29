"""Probe the isotope and methane directions after scoring, with fixed IP alternatives."""
import json
import os
from pathlib import Path

import jax
import numpy as np

from components import calibrated
from detector import response, sample
from forecast import read
from isotopes import load_iso
from observations import Observation, inputs, matched, means, total
from retrieval import fit


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    ar,_,high,pred = load_iso()
    y = np.load(dest.parent.parent/"score/released.npy")
    c = total(g,"correlated")
    b,sel = matched(g,.99)
    f0 = read("isoMeans/fits.npz")
    f1 = read("isoNative/fits.npz")
    uniform = f1["uniform_f"]
    primary = jax.jit(pred)
    project = jax.jit(lambda q,f,rat,a,s:sample(a,s,high(q,f,rat)))
    rng = np.random.default_rng(107426)
    results,store = {},{}
    wave = g["wave"]
    tests = {"native":g["use"],"means":None,"strict":sel,"guard":g["use"]&~g["guard"],
             "noBlue":g["use"]&~((wave>3.05)&(wave<3.28)),
             "noCore":g["use"]&~((wave>3.28)&(wave<3.36)),
             "noPeaks":g["use"]&~(~g["d"]&np.isin(g["col"],[473,476,559,677])),
             "noRed":g["use"]&~((wave>4.72)&(wave<4.89))}
    masks = {**tests,**{k:g["use"] for k in ("formal","base","wide","plus","minus","red","blue","cool","hot","smooth")}}
    for name,use in masks.items():
        obs = means(g,c) if use is None else Observation(y,total(g,name) if name in ("formal","base") else c,wave,mask=use)
        src = f0 if use is None else f1
        calc = primary
        if name not in tests and name not in ("formal","base"):
            start,s = response(np.asarray(ar.nu_grid),g,variant=name)
            calc = lambda p,f,r:project(p,f,r,start,s)
        def estimate(tag,key,rat=1.,other=1.,model="uniform"):
            weights = np.array([rat,other],float)
            n = name+"_"+tag
            fun = lambda p:np.asarray(calc(p,src[model+"_f"],weights))
            result = fit(obs,fun,src[key+"_p"],src[key+"_free"],name=n)
            if not result.status:
                result = fit(obs,fun,result.p,result.free,name=n+"_retry")
            result.pack(store,n)
            return result
        ref = estimate("earth","uniform")
        no = estimate("main","ratio0.0-1.0",0.)
        noco = estimate("noCO","noCO",model="noCO")
        methane = estimate("noCH4","noCH4",model="noCH4")
        data = dict(chi=ref.cost,noMinorCO=no.cost-ref.cost,noCO=noco.cost-ref.cost,
                    noCH4=methane.cost-ref.cost,logCO=ref.p[5],logCH4=ref.p[6])
        if name in ("native","means","strict","guard"):
            trials = {"0":no.cost-ref.cost,"1":0.}
            for scale in (.02,.1,.25,.5,2.,4.,8.):
                r = estimate("frac"+str(scale),"uniform" if scale>=.25 else "ratio0.0-1.0",scale)
                trials[str(scale)] = r.cost-ref.cost
            data["profile"] = trials
            d = np.geomspace(.001,8.,27)
            columns = np.array([np.asarray(calc(no.p,uniform,np.array([v,1.]))) for v in d]).T
            data["scan"] = calibrated(obs,no,no.cost-ref.cost,columns,rng)
            store[name+"_scan"] = columns
        print(name,"omissions",data,flush=True)
        results[name] = data
        np.savez(dest.with_name("fits.npz"),**store)
        dest.with_name("patterns.json").write_text(json.dumps(results,indent=2))
    dest.write_text(json.dumps(dict(summary="Post-test grouped minor CO and methane comparisons. No independent isotope identification.",
        metrics={k:dict(value=v["noMinorCO"],unit="chi2") for k,v in results.items()})))


if __name__=="__main__":
    run()
