"""Exploratory relative velocity information at fixed and uncertain calibration."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from exojax.postproc.response import sampling
from exojax.utils.information import orthramp_gaussian
from detector import response, sample
from forecast import read
from isotopes import load_iso
from model import composition, SCALE, START
from observations import inputs, means, Observation, total, matched
from retrieval import fit, index


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(dest.parent.parent/"score/released.npy")
    art,grid,high,_ = load_iso()
    masses = jnp.array([t.molmass for t in grid])
    det = read("responseA/detector.npz")
    nu,a,w = (jnp.asarray(det[k]) for k in ("nu","start","weights"))
    np.testing.assert_array_equal(nu,art.nu_grid)
    optics = {k:response(np.asarray(nu),g,variant=k) for k in ("plus","minus","wide","narrow")}
    # Shift only the atmospheric depth. The stellar spectrum stays in its own frame.
    shift = jax.jit(lambda z,v:sample(a,w,sampling(nu,nu,z,v)))
    engine = jax.jit(lambda p,f,v:shift(high(p,f),v))
    high_fixed = jax.jit(lambda p,f,b:high(p,f,bulk=b))
    c = total(g,"correlated")
    bs,cs = matched(g,.99)
    obs = dict(means=means(g,c),native=Observation(y,c,g["wave"],mask=g["use"]),
               strictMeans=means(g,c,bs),strictNative=Observation(y,c,g["wave"],mask=cs))
    report,store,metrics = {},{},{}
    for key in ("means","native"):
        ref = read(("isoMeans" if key=="means" else "isoNative")+"/fits.npz")
        p,f = ref["uniform_p"],ref["uniform_f"]
        bulk = composition(10.**p[3:10,None]*f,masses)
        z = high_fixed(p,f,bulk)
        r0 = ref["uniform_y"]
        np.testing.assert_allclose(shift(z,0.),r0,atol=1.e-5,rtol=0.)
        def derivative(x,h=2.):
            return np.asarray(shift(x,h)-shift(x,-h))/(2.*h)
        signals = {"all":derivative(z),"wideStep":derivative(z,10.)}
        # A species differential is a response template, not a separate moving atmosphere.
        for gas in ("CO","CH4","H2O","CO2","SO2"):
            other = f.copy()
            other[index(gas)] = 0.
            signals[gas] = derivative(z-high_fixed(p,other,bulk))
        cal = {k:np.asarray(sample(b,h,z)) for k,(b,h) in optics.items()}
        modes = np.column_stack([.5*(cal[m]-cal[n])*(g["d"]==i)
                  for m,n in (("plus","minus"),("wide","narrow")) for i in (0,1)])
        store[key+"_signals"] = np.column_stack(list(signals.values()))
        store[key+"_calibration"] = modes
        store["names"] = list(signals)
        table = {}
        for name,o in obs.items():
            white = lambda x:o.white(o.observe(x))
            j = white(ref["uniform_native_jac"])*SCALE[:12]
            constraints = (START[10:12]-p[10:12])/SCALE[10:12]
            row = {}
            for method in ("fixed","separate","free"):
                free = j[:,:10]
                prior = j[:,10:]
                mean = constraints
                if method=="separate":
                    prior = np.column_stack([prior,white(modes)])
                    mean = np.r_[mean,np.zeros(4)]
                if method=="free":
                    free = np.column_stack([free,white(modes)])
                r = orthramp_gaussian(o.residual(r0),free,white(store[key+"_signals"]),
                            np.ones(len(free)),gaussian_modes=prior,mode_mean=mean)
                row[method] = {tag:dict(sigma=float(r["q"][i]**-.5),value=float(r["amplitude"][i]),
                                  gain=float(r["delta_objective"][i])) for i,tag in enumerate(signals)}
            table[name] = row
            print(key,name,{k:s["all"] for k,s in row.items()},flush=True)
        result = []
        for v in (-45.,-30.,-20.,-15.,-10.,-7.5,-5.,-2.5,0.,2.5,5.,10.,15.,20.,30.,45.):
            fn = lambda q:np.asarray(engine(q,f,v))
            sol = fit(obs[key],fn,p,name=f"{key}_{v}")
            if not sol.status:
                sol = fit(obs[key],fn,sol.p,name=f"{key}_{v}_retry")
            if v==0.:
                assert abs(sol.cost-ref["uniform_chi"]-ref["uniform_penalty"])<.005
            result.append(dict(velocity=v,cost=sol.cost,state=sol.p.tolist(),status=sol.status))
        report[key] = dict(local=table,profile=result)
        metrics[key] = dict(value=table[key]["separate"]["all"]["sigma"],unit="km/s")
        dest.with_name("velocity.json").write_text(json.dumps(report,indent=2))
        np.savez(dest.with_name("modes.npz"),**store)
    dest.write_text(json.dumps(dict(summary="Relative Doppler precision and calibration sensitivity. No independent wind test.",
                                   metrics=metrics)))


if __name__=="__main__":
    run()
