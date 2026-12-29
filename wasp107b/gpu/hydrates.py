"""Refit after adding terrestrial water isotopes with the ExoJAX Diffgrid tables."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from hapi import abundance

from detector import response,sample
from forecast import ROOT,read
from grid import geometry,OpaDiffgrid
from isotopes import MINOR,partition,line_model
from model import load,LOW,HIGH
from observations import inputs,total,means,Observation
from refits import extraction
from retrieval import fit,forward,output_metrics
from water import tables
from witness import evaluate

NODES = np.array([420.,545.,690.])
KEYS = ("uniform","COcap","CH4step","CH4sector","noCO","noCH4")


def setup(nu):
    # Restrict the nuisance minor grids near the known minima to fit on the A100.
    # At each original optimum compare against the independent direct correction.
    art = geometry(nu,48)
    def grid(opa):
        return OpaDiffgrid(opa,NODES,art.pressure)
    minor = [grid(line_model(k,nu)) for k in MINOR]
    minor.extend(grid(o) for i,o in enumerate(tables(nu)) if i!=0)
    art,opas,high,_ = load()
    for op in minor:
        op.check_pressure_grid(art.pressure)
    masses = jnp.array([op.molmass for op in opas])
    @jax.jit
    def predict(p,f,s,w,scale):
        primary,carbon,bulk = partition(p,f,jnp.ones(2),masses)
        water = primary[0]*10.**p[3]*scale
        primary = primary.at[0].multiply(1.-scale*(1.-abundance(1,1)))
        traces = (*carbon,water,water,water)
        t = jnp.full_like(art.pressure,p[1])
        extra = tuple((op.xsmatrix(t),a) for op,a in zip(minor,traces))
        return sample(s,w,high(p,primary,extra=extra,bulk=bulk))
    return predict


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    c = total(g,"correlated")
    full = Observation(y,c,g["wave"])
    public = read("singData/public.npz")
    det = read("responseA/detector.npz")
    op = (det["start"],det["weights"])
    alt = response(det["nu"],g,public=(public["wave"],public["width"]),order=16)
    fn = setup(det["nu"])
    check = read("waterLines/changes.npz")
    report,output,results = {},{},{}
    for folder,obs,operator in (("isoMeans",means(g,c),op),
            ("isoNative",Observation(y,c,g["wave"],mask=g["use"]),op),
            ("singFits",extraction(public,"sing"),alt)):
        tab = read(folder+"/fits.npz")
        s,w = map(jnp.asarray,operator)
        direct,model,changes = {},{},{}
        for tag in KEYS:
            key = ("sing_" if folder=="singFits" else "")+tag
            name = folder+"_"+tag
            p = tab[key+"_p"]
            # All spectra share the same prescribed pressure profiles.
            f,other = tab.get(key+"_f"),tab.get(key+"_other")
            if f is None:
                ref = read("isoMeans/fits.npz")
                f,other = ref[tag+"_f"],ref.get(tag+"_other")
            def predicted(q,scale=1.):
                return forward(lambda q,r:fn(q,r,s,w,scale),f,other)(q)
            def norm(v):
                return float(np.linalg.norm(obs.white(obs.observe(v))))
            z = predicted(p)
            a = changes[tag] = dict(original=norm(predicted(p,0.)-tab[key+"_y"]),
                         displacement=norm(z-tab[key+"_y"]))
            if name+"_minor" in check:
                a["direct_error"] = norm(z-tab[key+"_y"]-check[name+"_minor"])
            direct[tag] = z
            low,high = LOW.copy(),HIGH.copy()
            low[1],high[1] = NODES[[0,-1]]
            if tag=="COcap":
                high[5] = np.log10(.02)
            start = p.copy()
            free = tab[key+"_free"]
            start[free] = np.clip(start[free],low[free]+.001,high[free]-.001)
            sol = fit(obs,predicted,start,free,name=name,bounds=(low,high))
            if not sol.status:
                sol = fit(obs,predicted,sol.p,sol.free,name=name+"_retry",bounds=(low,high))
            a.update(cost=sol.cost,temperature=sol.p[1],status=int(sol.status))
            results[name] = sol
            sol.pack(output,name)
            model[tag] = sol.y
        if folder=="isoMeans":
            report["fixed"] = evaluate(full,direct,tab)
            pars = {tag+"_p":results[folder+"_"+tag].p for tag in KEYS}
            report["refit"] = evaluate(full,model,pars)
        report[folder] = changes
        print(folder,changes,flush=True)
        np.savez(out.with_name("fits.npz"),**output)
        out.with_name("effects.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Revised G395H fits and pair diagnostics with terrestrial HDO, H2(17)O and H2(18)O. Inspect the temperature range and interpolation changes.",
                 metrics=output_metrics(results))))


if __name__=="__main__":
    run()
