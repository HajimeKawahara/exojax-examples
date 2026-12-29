"""Isolate blue coverage, masks and detector-level assumptions in the Fig. 2 fit."""
import os
import json
from itertools import product
from pathlib import Path

import jax
import numpy as np

from detector import response, sample
from forecast import read
from isotopes import load_iso
from observations import inputs, Observation, means, total
from refits import extraction
from retrieval import fit, forward, output_metrics


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    ref = read("singFits/fits.npz")
    template = read("isoMeans/fits.npz")
    data = read("singData/public.npz")
    wave,r,s = (data[k] for k in ("wave","radius","sigma"))
    full = np.ones(len(wave),bool)
    both = np.isin(np.arange(len(wave)),g["bin_index"])
    gap = np.argmin(abs(wave-3.31866107))
    blue = wave<g["lo"].min()
    red = wave>g["hi"].max()
    tests = {"noBlue":~blue,"noEdges":~(red|blue),"overlap":both,
             "addBlue":data["strict"]|blue,"noGap":np.arange(len(wave))!=gap,
             "noCore":abs(wave-3.32)>.04,"fixed":full,"floating":full,
             "fixedMassRadius":full,"noMinor":full}
    art,_,high,native = load_iso()
    a,w = response(np.asarray(art.nu_grid),g,public=(wave,data["width"]),order=16)
    engine = jax.jit(lambda p,f,z:sample(a,w,high(p,f,z)))
    results,values = {},{}
    for name,m in tests.items():
        offset = data["detector"]*{"fixed":0.,"floating":1500.}.get(name,150.)
        obs = Observation(r*r*1.e6,np.diag((r*s*2.e6)**2)+np.outer(offset,offset),wave,mask=m)
        values[name+"_mask"] = m
        weights = np.zeros(2) if name=="noMinor" else np.ones(2)
        for key in ("uniform","noCO","noCH4","noSO2"):
            label = name+"_"+key
            p = ref["sing_"+key+"_p"].copy()
            free = template[key+"_free"]
            if name=="fixedMassRadius":
                p[10:12] = .096,.67
                free = free[free<10]
            fn = forward(lambda q,f:engine(q,f,weights),template[key+"_f"])
            sol = fit(obs,fn,p,free,name=label)
            if name in ("noBlue","noEdges","overlap","addBlue") or not sol.status:
                alt = fit(obs,fn,template[key+"_p"],free,name=label+"_alternate")
                if alt.cost<sol.cost:
                    sol = alt
            sol.pack(values,label)
            results[label] = sol
        np.savez(dest.with_name("fits.npz"),**values)
    # Cross the measured depths, covariance and response on the common 357 bins.
    # The crossed likelihoods diagnose shifts and carry no independent evidence.
    sing = extraction(data,"singStrict")
    exo = means(g,total(g,"correlated"),g["coverage"]>=.99)
    np.testing.assert_allclose(sing.wave,exo.wave)
    options = (sing,exo)
    calibrated = jax.jit(native)
    for i,j,k in product((0,1),repeat=3):
        obs = Observation(options[i].data,options[j].cov,sing.wave)
        def calc(q,f):
            if k:
                return exo.observe(np.asarray(calibrated(q,f)))
            return sing.observe(np.asarray(engine(q,f,np.ones(2))))
        for key in ("uniform","noCO","noCH4","noSO2"):
            label = f"cross{i}{j}{k}_"+key
            fn = forward(calc,template[key+"_f"])
            starts = [ref["singStrict_"+key+"_p"],template[key+"_p"]]
            pair = [fit(obs,fn,p,template[key+"_free"],name=label) for p in starts]
            sol = min(pair,key=lambda x:x.cost)
            if not sol.status:
                sol = fit(obs,fn,sol.p,sol.free,name=label+"_retry")
            values[label+"_spread"] = abs(pair[0].cost-pair[1].cost)
            sol.pack(values,label)
            results[label] = sol
        np.savez(dest.with_name("fits.npz"),**values)
    dest.write_text(json.dumps(dict(summary="Coverage and detector sensitivities for the published spectrum. No new photons.",
                                   metrics=output_metrics(results))))


if __name__=="__main__":
    run()
