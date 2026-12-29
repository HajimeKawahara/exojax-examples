"""Individual CO isotopologue checks after inspecting the grouped response."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from components import calibrated
from detector import response, sample
from forecast import read, ROOT
from grid import geometry
from isotopes import partition, FRACTION, MINOR, TEMPS, line_model, OpaDiffgrid
from model import load
from observations import inputs, matched, means, Observation, total
from refits import extraction
from retrieval import fit


def prediction(nu):
    from hapi import abundance
    rare_co2 = abundance(2,2)
    art = geometry(nu,48)
    tables = [OpaDiffgrid(line_model(k,nu),TEMPS,art.pressure) for k in MINOR]
    art,grid,trans,_ = load()
    masses = jnp.asarray([t.molmass for t in grid])
    def calculate(p,f,scale,start,weights):
        main,extra,bg = partition(p,f,jnp.ones(2),masses)
        # The optional third scale changes 13CO2. Keep both parent totals fixed.
        main = main.at[2].add(f[2]*(jnp.asarray(FRACTION)@(1.-scale[:2])))
        amounts = (extra[0]*scale[0],extra[1]*scale[1],*extra[2:])
        if len(scale)==3:
            main = main.at[1].add(f[1]*rare_co2*(1.-scale[2]))
            amounts = (*amounts[:2],extra[2]*scale[2],*extra[3:])
        t = jnp.full_like(art.pressure,p[1])
        terms = tuple((table.xsmatrix(t),vmr) for table,vmr in zip(tables,amounts))
        return sample(start,weights,trans(p,main,extra=terms,bulk=bg))
    return jax.jit(calculate)


def run():
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    y = np.load(ROOT/"score/released.npy")
    sing = read("singData/public.npz")
    inst = read("responseA/detector.npz")
    ref = read("isoNative/fits.npz")
    forecasts = read("isoMeans/fits.npz")
    public = read("singFits/fits.npz")
    f = ref["uniform_f"]
    fn = prediction(inst["nu"])
    rng = np.random.default_rng(1075588)
    report,values = {},{}
    for case in ("native","means","Fig2","strict","guard","smooth","red","blue","colored"):
        mask = matched(g,.99)[1] if case=="strict" else g["use"].copy()
        if case=="guard":
            mask &= ~g["guard"]
        obs = Observation(y,c,g["wave"],mask=mask)
        a,w = inst["start"],inst["weights"]
        sol = ref
        if case=="means":
            obs,sol = means(g,c),forecasts
        if case=="Fig2":
            obs = extraction(sing,"sing")
            a,w = response(inst["nu"],g,public=(sing["wave"],sing["width"]),order=16)
            sol = {k[5:]:v for k,v in public.items() if k.startswith("sing_")}
        if case in ("smooth","red","blue"):
            a,w = response(inst["nu"],g,variant=case)
        a,w = jnp.asarray(a),jnp.asarray(w)
        base = "color" if case=="colored" else "uniform"
        def predict(p,z):
            return np.asarray(fn(p,f,z,a,w))
        if case in ("native","means","Fig2","colored"):
            np.testing.assert_allclose(predict(sol[base+"_p"],np.ones(2)),sol[base+"_y"],rtol=0.,atol=.0001)
        def optimize(z,p):
            calc = lambda q:predict(q,z)
            p = p.copy()
            p[3:10] = np.clip(p[3:10],-10.,-.51)
            result = fit(obs,calc,p,sol[base+"_free"],name=f"{case}_{z}")
            if not result.status:
                result = fit(obs,calc,result.p,result.free,name=case+"_retry")
            return result
        nominal = optimize(np.ones(2),sol[base+"_p"])
        row = {"nominal":nominal.cost}
        for i,key in enumerate(("13CO","C18O")):
            def ratio(x):
                scale = np.ones(2)
                scale[i] = x
                return scale
            zero = optimize(ratio(0.),nominal.p)
            if case in ("native","means"):
                second = optimize(ratio(0.),sol["ratio0.0-1.0_p"])
                zero = min((zero,second),key=lambda v:v.cost)
            profile = {"0.0":zero.cost-nominal.cost,"1.0":0.}
            zero.pack(values,case+"_no"+key)
            item = dict(profile=profile)
            if case in ("native","means","Fig2"):
                scales = (.02,.1,.25,.5,2.,4.,8.,16.) if case=="native" else (.25,.5,2.,4.)
                for scale in scales:
                    m = optimize(ratio(scale),zero.p if scale<.2 else nominal.p)
                    profile[str(scale)] = m.cost-nominal.cost
                    m.pack(values,f"{case}_{key}_{scale}")
                spectra = np.column_stack([predict(zero.p,ratio(x)) for x in np.geomspace(.001,16.,31)])
                item["scan"] = calibrated(obs,zero,zero.cost-nominal.cost-min(profile.values()),spectra,rng)
            row[key] = item
            print(case,key,profile,flush=True)
        report[case] = row
        np.savez(out.with_name("fits.npz"),**values)
        out.with_name("fractions.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Individual CO isotope sensitivity is exploratory and conditional on the other isotope.",
        metrics={k:dict(value=v["13CO"]["profile"]["0.0"],unit="chi2") for k,v in report.items()})))


if __name__=="__main__":
    run()
