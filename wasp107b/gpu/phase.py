"""Explore bin registration with the same wavelength support and full atmosphere."""
import csv
import json
import os
from pathlib import Path

import jax
import numpy as np

from attribution import summary
from forecast import read
from isotopes import load_iso
from observations import inputs, total
from recovery import operators, estimate
from retrieval import fit, forward, output_metrics

TESTS = ("H2O","CO","CH4")


def observations(g,c):
    base = operators(g,c)
    for k in ("native","published_edges","weighted"):
        yield k,base[k]
    for i in range(1,10):
        boundary = g["blo"]+(g["bhi"]-g["blo"])*(i/10.)
        yield f"shift{i}",(base if i==5 else operators(dict(g,blo=boundary,bhi=boundary),c))["half_bin"]


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    y = np.load(dest.parent.parent/"score/released.npy")
    base = read("isoMeans/fits.npz")
    native = read("isoNative/fits.npz")
    others = read("sampling/fits.npz")
    known = {"native":(native,""),"published_edges":(base,""),"weighted":(others,"weighted_"),
             "shift5":(others,"half_bin_")}
    layers = read("isoLayers/jacobian.npz")
    _,_,_,predict = load_iso()
    fn = jax.jit(predict)
    fits,results,rows = {},{},[]
    for case,obs in observations(g,c):
        obs.data = obs.observe(y)
        if case in known:
            row = summary(*known[case])
        else:
            for tag in ("uniform",*("no"+s for s in TESTS)):
                label = case+"_"+tag
                model = forward(fn,base[tag+"_f"])
                sol = fit(obs,model,base[tag+"_p"],base[tag+"_free"],name=label)
                alt = fit(obs,model,native[tag+"_p"],native[tag+"_free"],name=label+"_second")
                fits[label+"_spread"] = abs(sol.cost-alt.cost)
                if alt.cost<sol.cost:
                    sol = alt
                if not sol.status:
                    sol = fit(obs,model,sol.p,sol.free,name=label+"_retry")
                sol.pack(fits,label)
                results[label] = sol
            row = summary(fits,case+"_")
        row.update(case=case,n=len(obs.data))
        for k in TESTS:
            jac = base["uniform_native_jac"]
            _,q = estimate(obs,jac[:,3+("H2O","CO2","CO","CH4").index(k)],jac,k)
            row[k+"_sigma"] = 1./np.sqrt(q)
            other = layers["omit_"+k]
            _,val = estimate(obs,other,jac,k)
            row[k+"_omit_q"] = val
        rows.append(row)
        np.savez(dest.with_name("fits.npz"),**fits)
    with dest.with_name("phase.csv").open("w") as f:
        writer = csv.DictWriter(f,["case","n"]+sorted(set().union(*rows)-{"case","n"}))
        writer.writeheader()
        writer.writerows(rows)
    dest.write_text(json.dumps(dict(summary="Sampling sensitivity over nine bin phases, published edges, variance weights and native support. One transit.",
                                   metrics=output_metrics(results))))


if __name__=="__main__":
    run()
