"""Test whether resolved line structure localizes water, carbon dioxide or sulfur dioxide."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np

from detector import response,sample
from forecast import ROOT,read
from increment import decomposition
from isotopes import load_iso
from observations import Observation,inputs,matched,means,total
from refits import extraction
from retrieval import BASE,factors,forward,index,fit


def run(mode,*gases):
    out = Path(os.environ["MCEG_RESULT"])
    audit = mode.endswith("+")
    if audit:
        mode = mode[:-1]
        previous = read("altitudeReference/fits.npz")
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    c = total(g,"broad" if mode=="broad" else "correlated")
    b,col = matched(g,.99 if mode=="strict" else 0.)
    samples = {"isoMeans":means(g,c,b),"isoNative":Observation(y,c,g["wave"],mask=col)}
    art,_,high,predict = load_iso(gradient=mode=="gradient")
    engine = jax.jit(predict)
    free = BASE+{"color":(14,),"gradient":(12,)}.get(mode,())
    if mode=="reference":
        data = read("singData/public.npz")
        samples["singFits"] = extraction(data,"sing")
        a,w = response(np.asarray(art.nu_grid),g,public=(data["wave"],data["width"]),order=16)
        public = jax.jit(lambda p,f,s,r:sample(s,r,high(p,f)))
    transition = float(read("isoMeans/fits.npz")["cloud_bar"])
    z = np.asarray(art.pressure)
    cases = dict(uniform=(None,factors(z),None))
    for gas in gases:
        i = index(gas)
        for scale in (.04,.2,1.):
            f = factors(z,gas,"step",transition*scale)
            cases[gas+"_loss_"+str(scale)] = (i,f,None)
            if gas=="SO2":
                f = f.copy()
                f[i] = 1.01-f[i]
                cases[gas+"_upper_"+str(scale)] = (i,f,None)
        cases[gas+"_sector"] = (i,factors(z),factors(z,gas,"poor"))
    values,report,metrics = {},{},{}
    trials = {}
    for source,obs in samples.items():
        if source=="singFits":
            engine = lambda p,f:public(p,f,a,w)
        r = read(source+"/fits.npz")
        p0 = r["sing_uniform_p" if source=="singFits" else "uniform_p"]
        costs = report[source] = {}
        for key,(i,f,other) in cases.items():
            label = source+"_"+key
            fn = forward(engine,f,other)
            starts = [p0]
            if i is not None:
                q = trials[source+"_uniform"].p.copy()
                q[3:10] = np.clip(q[3:10],-10.,-.51)
                q[3+i] = min(-1.,q[3+i]+(.5 if other is not None else 1.45))
                starts = [trials[source+"_uniform"].p,q]
                if audit and "_loss_" in key:
                    # Exchange the optima of shallow and deep depletion. The
                    # abundance at the deepest start can differ by several dex.
                    gas = key.split("_")[0]
                    for scale in (.04,1.):
                        starts.append(previous[f"{source}_{gas}_loss_{scale}_p"])
            results = [fit(obs,fn,x,free,name=label) for x in starts]
            for j,trial in enumerate(results):
                if not trial.status:
                    results[j] = fit(obs,fn,trial.p,free,name=label+"_retry",maxiter=170)
            s = min((v for v in results if v.status>0),key=lambda t:t.cost)
            values[label+"_starts"] = np.array([(a.cost,a.status) for a in results])
            s.pack(values,label)
            trials[label] = s
            delta = s.cost-trials[source+"_uniform"].cost
            costs[key] = dict(delta=delta,cost=s.cost,spread=max(v.cost for v in results)-s.cost,status=int(s.status))
            metrics[label] = dict(value=delta,unit="chi2")
        np.savez(out.with_name("fits.npz"),**values)
    forecasts = {key:trials["isoMeans_"+key].y for key in cases}
    report["fixed"] = decomposition(samples["isoNative"],samples["isoMeans"],forecasts,
                                    [("uniform",key) for key in cases if key!="uniform"])
    out.with_name("altitude.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Exploratory pressure and area alternatives with nuisance profiles and conditional native log gains.",
                                   metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
