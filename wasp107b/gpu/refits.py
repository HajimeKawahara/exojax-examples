"""Compare equal support, extraction and physical nuisance choices with identical gas tables."""
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import chi2

from detector import response, sample
from forecast import read, ROOT
from isotopes import load_iso
from model import GASES, HIGH, LOW
from observations import Observation, inputs, matched, means, total
from retrieval import fit, forward, output_metrics
from stress import fractional, spot_factor

CORE = ("uniform",*("no"+key for key in GASES),"clear","color")
RIVALS = ("COcap","COsector","CH4step","CH4sector")
CHECKS = ("uniform","noH2O","noCO2","noCO","noCH4","noSO2","clear")
# Sing et al. Extended Data Table 2. Use as transported parameters only.
PUBLISHED = {"ATMO":(482.,-1.85,-3.33,-2.70,-6.03,-5.06,-6.38,-3.48),
             "NEMESIS":(474.,-1.72,-2.62,-3.85,-6.14,-4.59,-8.12,-7.10)}


def extraction(data,mode):
    r,s,d = data["radius"],data["sigma"],data["detector"]
    mask = data["strict"] if mode=="singStrict" else None
    step = d*150.e-6
    if mode=="singRadius":
        y,err,step = r,s,step/(2.*r)
    else:
        y,err,step = r*r*1.e6,2.*r*s*1.e6,step*1.e6
    return Observation(y,np.diag(err**2)+np.outer(step,step),data["wave"],mask=mask)


def run(fits,source,*settings):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = None if source=="means" else np.load(ROOT/source/"released.npy")
    ref = read(fits+"/fits.npz")
    art,_,high,predict = load_iso(gradient=any(s.endswith("gradient") for s in settings))
    engine = jax.jit(predict)
    other = jax.jit(lambda p,f,s,w:sample(s,w,high(p,f)))
    values,results = {},{}
    for setting in settings:
        mode,_,change = setting.partition("/")
        print("Setting",mode,flush=True)
        variant = mode if mode in ("base","formal","broad","narrow","ld","diagonal") else "correlated"
        c = total(g,variant,{"fixed":0.,"floating":1500.}.get(mode,150.))
        bins,cols = matched(g,.99 if mode=="strict" else 0.)
        if mode=="guard":
            bins &= g["b"]@g["guard"]==0.
            cols &= ~g["guard"]
        obs = means(g,c,bins) if y is None else Observation(y,c,g["wave"],mask=None if mode=="all" else cols)
        fn = engine
        keys = CHECKS
        if mode in ("all","strict","reference"):
            keys = CORE+RIVALS
        if mode=="fixed_bulk":
            keys = CORE
        if mode=="coarse":
            # Independent of fitted features. Keep the 0.04 um block geometry.
            block = np.floor((g["wave"]-2.87)/.04)+100.*g["d"]
            b = (block==np.unique(block[cols])[:,None])*cols*(g["hi"]-g["lo"])
            b /= b.sum(1)[:,None]
            obs = Observation(b@y,b@c@b.T,b@g["wave"],b)
            keys = CORE
        if mode.startswith("sing") or mode.startswith("ip_"):
            public = None
            key = mode.removeprefix("ip_")
            if mode.startswith("sing"):
                data = read("singData/public.npz")
                obs = extraction(data,mode)
                public = data["wave"],data["width"]
                key = "smooth" if mode=="singSmooth" else "base"
                keys = CORE+RIVALS if mode in ("sing","singStrict") else ("uniform","noCO","noCH4")
            start,weights = response(np.asarray(art.nu_grid),g,variant=key,public=public,
                                     order=16 if public else 5)
            a,w = jnp.asarray(start),jnp.asarray(weights)
            def fn(p,f):
                z = other(p,f,a,w)
                return jnp.sqrt(z*1.e-6) if mode=="singRadius" else z
        if mode in ("noMinor","half","double","onlyCO","onlyCO2"):
            scale = {"noMinor":[0.,0.],"half":[.5,.5],"double":[2.,2.],"onlyCO":[1.,0.],"onlyCO2":[0.,1.]}[mode]
            fn = lambda p,f: engine(p,f,np.array(scale))
        if change:
            assert change in ("colored","partial","steep","gradient")
            anchor = read(("singFits" if mode.startswith("sing") else
                           "pairedMeans" if y is None else "pairedNative")+"/fits.npz")
            keys = ("uniform","noCH4","noCO")
            mode = change
        spot = spot_factor(art.nu_grid) if mode=="spot" else None
        for key in keys:
            label = setting.replace("/","_")+"_"+key
            p = ref[key+"_p"].copy()
            free = tuple(ref[key+"_free"])
            if mode=="fixed_bulk":
                p[10:12] = .096,.67
                free = tuple(k for k in free if k not in (10,11))
            calc = forward(fn,ref[key+"_f"],ref.get(key+"_other"))
            low,highs = LOW.copy(),HIGH.copy()
            if key=="COcap":
                highs[5] = np.log10(.02)
            if mode in ("spot","partial","gradient","colored","steep"):
                idx = dict(gradient=12,steep=13).get(mode,14)
                free += (idx,)
                p[idx] = dict(gradient=-.01,steep=.5,colored=.5).get(mode,.03)
                if mode in ("spot","partial"):
                    low[idx],highs[idx] = 0.,.2 if mode=="spot" else .9
                    calc = fractional(calc,spot)
            sol = fit(obs,calc,p,free,name=label,bounds=(low,highs))
            if not sol.status:
                sol = fit(obs,calc,sol.p,free,name=label+"_retry",bounds=(low,highs))
            if change:
                q = anchor[setting.split("/")[0]+"_"+key+"_p"].copy()
                q[idx] = dict(colored=-.15,partial=.18,steep=2.,gradient=.025)[change]
                alt = fit(obs,calc,q,free,name=label+"_anchor",bounds=(low,highs),maxiter=160)
                values[label+"_starts"] = np.array([[a.cost,a.status] for a in (sol,alt)])
                sol = min((a for a in (sol,alt) if a.status>0),key=lambda a:a.cost)
            elif key=="uniform" and mode in ("sing","singStrict","reference","strict","gradient","all"):
                q = p.copy()
                q[0] -= 800.
                q[1] = 750.
                q[2:10] += .7
                if mode=="gradient":
                    q[12] = .025
                alt = fit(obs,calc,q,free,name=label+"_alternate",bounds=(low,highs))
                values[label+"_second_cost"] = max(sol.cost,alt.cost)
                if alt.cost<sol.cost:
                    sol = alt
            if mode=="coarse":
                for j in ("uniform","noH2O","noCO2"):
                    q = p.copy()
                    q[list(free)] = ref[j+"_p"][list(free)]
                    q[3:10] = np.where((q[3:10]<-10.)&(p[3:10]>-10.),p[3:10],q[3:10])
                    alt = fit(obs,calc,q,free,name=label+"_"+j)
                    if alt.cost<sol.cost:
                        sol = alt
                values[label+"_n"] = len(obs.data)+2
                values[label+"_absolute"] = chi2.sf(sol.cost,len(obs.data)+2)
            sol.pack(values,label)
            results[label] = sol
        if mode in ("sing","singStrict","reference","strict","all"):
            for model,state in PUBLISHED.items():
                p = results[mode+"_uniform"].p.copy()
                p[1],p[3:10] = state[0],state[1:]
                label = mode+"_"+model
                sol = fit(obs,forward(fn,ref["uniform_f"]),p,(0,2,10,11),name=label)
                sol.pack(values,label)
                results[label] = sol
        np.savez(dest.with_name("fits.npz"),**values)
    dest.write_text(json.dumps(dict(summary="Physical refits on fixed masks and nuisance choices. Compare omissions only within setting.",
                                   metrics=output_metrics(results))))


if __name__=="__main__":
    run(*sys.argv[1:])
