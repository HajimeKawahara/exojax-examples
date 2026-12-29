"""Separate the hydrostatic temperature response from line opacity sensitivity."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from exojax.utils.information import orthramp_gaussian
from detector import sample
from forecast import ROOT, read
from isotopes import MINOR, TEMPS, partition, line_model, OpaDiffgrid
from model import SCALE, START, LOW, HIGH, GASES, load
from observations import inputs, means, Observation, total, matched
from retrieval import fit


def engine():
    art,major,atmosphere,_ = load()
    nu = np.asarray(art.nu_grid)
    minor = [OpaDiffgrid(line_model(k,nu),TEMPS,art.pressure) for k in MINOR]
    for opa in minor:
        opa.check_pressure_grid(art.pressure)
    masses = jnp.array([t.molmass for t in major])
    det = read("responseA/detector.npz")
    a,w = jnp.asarray(det["start"]),jnp.asarray(det["weights"])

    @jax.jit
    def calc(p,f,offset):
        primary,trace,bulk = partition(p,f,jnp.ones(2),masses)
        def xs(table,j):
            return table.xsmatrix(jnp.full_like(art.pressure,p[1]+offset[j]))
        tables = tuple(xs(t,i) for i,t in enumerate(major))
        extra = tuple((xs(t,j),v) for t,j,v in zip(minor,(2,2,1,1,1),trace))
        return sample(a,w,atmosphere(p,primary,tables,extra,bulk))

    return calc


def local(obs,j,r,s,prior,color):
    # A common temperature changes both structure and line coefficients.
    # Freeing the temperature offset probes their internal consistency.
    lines = s.sum(1)
    structure = j[:,1]-lines
    x = np.delete(j[:,:10]*SCALE[:10],1,axis=1)
    if color is not None:
        x = np.column_stack([x,color])
    def solve(other,signals):
        h = orthramp_gaussian(r,other,signals,np.ones_like(r),
                gaussian_modes=j[:,10:12]*SCALE[10:12],mode_mean=prior)
        return [dict(sd=float(q**-.5),delta=float(a),gain=float(v))
                for q,a,v in zip(h["q"],h["amplitude"],h["delta_objective"])]
    core = solve(x,np.column_stack([j[:,1],structure,lines]))
    free = np.column_stack([x,j[:,1]*SCALE[1]])
    checks = solve(free,np.column_stack([lines,s]))
    return dict(zip(["combined","structure","opacity","offset",*GASES],core+checks))


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    c = total(g,"correlated")
    bins,cols = matched(g,.99)
    experiments = dict(means=means(g,c),columns=Observation(y,c,g["wave"],mask=g["use"]),
                       strictMeans=means(g,c,bins),strictColumns=Observation(y,c,g["wave"],mask=cols))
    calc = engine()
    report,values,metrics = {},{},{}
    zero = np.zeros(7)
    for src,label in (("isoMeans","means"),("isoNative","columns")):
        ref = read(src+"/fits.npz")
        x = ref["uniform_p"]
        f = ref["uniform_f"]
        def predict(p,d=zero):
            return np.asarray(calc(p,f,d))
        y0 = predict(x)
        np.testing.assert_allclose(y0,ref["uniform_y"],atol=1.e-5,rtol=0.)
        j = ref["uniform_native_jac"]
        s = np.column_stack([(predict(x,d)-predict(x,-d))/.1 for d in np.eye(7)*.05])
        h = np.ones(7)*.05
        np.testing.assert_allclose(s.sum(1),(predict(x,h)-predict(x,-h))/.1,atol=2.e-5,rtol=1.e-4)
        delta = np.eye(len(x))[14]*.001
        color = (predict(x+delta)-predict(x-delta))/.002
        values[label+"_gas"] = s
        values[label+"_structure"] = j[:,1]-s.sum(1)
        rows = report[label] = {}
        for name,obs in experiments.items():
            white = lambda t:obs.white(obs.observe(t))
            for slope in (False,True):
                key = name+("_slope" if slope else "")
                t = local(obs,white(j),obs.residual(y0),white(s),
                    (START[10:12]-x[10:12])/SCALE[10:12],white(color) if slope else None)
                rows[key] = t
                print(label,key,"sd",np.round([v["sd"] for v in t.values()],2),flush=True)
        obj = experiments[label]
        for group,v in (("all",np.ones(7)),("water",np.eye(7)[0])):
            profile = {}
            for shift in (-200.,-100.,0.,100.,200.):
                lo,hi = LOW.copy(),HIGH.copy()
                lo[1] += max(-shift,0.)
                hi[1] -= max(shift,0.)
                key = label+"_"+group+"_"+str(int(shift))
                a = fit(obj,lambda p:predict(p,v*shift),x,bounds=(lo,hi),name=key)
                if not a.status:
                    a = fit(obj,lambda p:predict(p,v*shift),a.p,bounds=(lo,hi),name=key+"_retry")
                a.pack(values,key)
                profile[shift] = dict(cost=a.cost,T=a.p[1],status=int(a.status))
                metrics[key] = dict(value=a.cost,unit="chi2")
            rows[group+"_profile"] = profile
        np.savez(out.with_name("results.npz"),**values)
        out.with_name("temperature.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Temperature consistency test using standard ExoJAX opacity temperatures. No kinetic or non-LTE inference.",metrics=metrics)))


if __name__=="__main__":
    run()
