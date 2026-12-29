"""Which physical changes move the failed sulfur prediction? No new tests."""
import gc
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from exact import Mass, SPECIES, sulfur, extend
from expand import teacher_for
from exojax.rt.planck import piB
from forecast import ROOT, read
from grid import geometry, wavenumber_grid, snapshot, OpaPremodit, teacher
from hitran import ranges
from instruments import project
from isotopes import partition, MINOR, line_model
from model import atmosphere
from observations import inputs, means, Observation, total
from detector import matrix
from transport import continuum, remove
from visits import rebin
from water import tables


def calculate(band,states,sweep=False):
    long = band=="long"
    limits = ranges["long"] if long else (1860.,3700.)
    nu = wavenumber_grid(*limits,1048576,xsmode="premodit")[0]
    make = teacher_for("long") if long else lambda k,v:(line_model if k in MINOR else teacher)(k,v)
    art = geometry(nu,132,top=1.e-10,bottom=10.)
    press = np.asarray(art.pressure)
    t = jnp.full_like(art.pressure,states[1][0][1])
    masses,grid = [],[]
    for gas in (*SPECIES,*MINOR):
        opa = make(gas,nu)
        if gas in SPECIES:
            masses.append(opa.molmass)
        grid.append(np.asarray(opa.xsmatrix(t,art.pressure)))
        del opa
        gc.collect()
        print(band,gas,flush=True)
    if long or sweep:
        hit = snapshot("SO2",*limits,ROOT/("longLines" if long else "midSulfur")/"SO2.npz")
        opa = OpaPremodit.from_snapshot(hit,nu,auto_trange=(300.,1000.),diffmode=1,
                     broadening_resolution=dict(mode="single",value=None),profile_kernel="real_space")
        alt = np.array(opa.xsmatrix(t,art.pressure))
        del opa
        if not sweep:
            water = [np.asarray(a.xsmatrix(t,art.pressure)) for a in tables(nu,limits)]
    trans = jax.jit(atmosphere(art,[Mass(m) for m in masses]))
    xs = tuple(map(jnp.asarray,grid))
    y = {}
    for name,q in zip(*states):
        p,f,bulk = sulfur(q,press)
        main,other,background = partition(p,f,np.ones(2),jnp.array(masses),bulk)
        p = extend(art,p,bulk[0])
        def depth(x=xs,extra=()):
            return np.asarray(trans(p,main,x[:7],tuple(zip(x[7:],other))+extra,background))
        y[name] = depth()
        if sweep:
            y[name+"_HITRAN"] = depth(xs[:4]+(alt,)+xs[5:])
        elif name=="constant" and long:
            y["SO2_HITRAN"] = depth(xs[:4]+(alt,)+xs[5:])
            minor = tuple((v,main[0]) for v in water[1:])
            y["H2O_HITRAN"] = depth((water[0],)+xs[1:],minor)
            y["both_HITRAN"] = depth((water[0],)+xs[1:4]+(alt,)+xs[5:],minor)
    return nu,y


def run(sweep=False):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    ref = read("chemMeans/chemistry.npz")["sulfurColor_p"]
    pressure = np.asarray(geometry(np.linspace(760.,2100.,128),132,top=1.e-10,bottom=10.).pressure)
    states = {"constant":ref}
    strengths = (.01,.03,.1) if sweep else (.5,.25,.1,.03,.01)
    scales = np.round(np.linspace(-5.,-4.,21),2) if sweep else (0,-7,-6,-5,-4,-3)
    for strength in strengths:
        for k in scales:
            v = ref.copy().astype(object)
            frac = strength if k==0 else strength+(1.-strength)/(1.+(10.**k/pressure)**4)
            v[-2] = ref[-2]+np.log10(frac)
            states[f"{strength}_{k}"] = v
    data = read("visitArchive/released.npz")
    edges,y,err = (data["MIRI_primary_"+k] for k in ("edges","depth","error"))
    w = edges.mean(0)
    h = read("reportedAxes/weights.npz")["MIRI_weights"]
    power = np.minimum(160.,40.+24.*(w-5.))
    g = inputs()
    c = total(g,"correlated")
    b = means(g,c)
    full = Observation(np.load(ROOT/"score/released.npy"),c,g["wave"],mask=g["use"])
    pred,results = {},{}
    for band in ("long","mid"):
        nu,values = calculate(band,(list(states),list(states.values())),sweep)
        z = np.column_stack(list(values.values()))
        if band=="long":
            colors = [(np.array([4.,14.]),np.ones(2)),(1.e4/nu[::-1],np.asarray(piB(4400.,nu[::-1])))]
            for tag,shift,r,j in (("long",0.,1.,0),("star",0.,1.,1),("blue",-.02,1.,1),
                                  ("red",.02,1.,1),("blur",0.,.7,1),("sharp",0.,1.3,1)):
                p = project(nu,z,edges+shift,r*power,order=16,illumination=colors[j],smear=False)
                pred[tag] = p
                for key,v in zip(values,p.T):
                    row = results.setdefault(key,{})
                    row[tag] = float(h@v)
                    if tag=="long":
                        residual = remove(continuum(w,2)/err[:,None],(y-v)/err)
                        row["MIRI_chi"] = float(residual@residual)
            source = read("regMIRI/predictions.npz")
            a = rebin(source,edges)[:,list(source["names"]).index("full_sulfurMeans"),-1]
            print("Direct integration change",np.max(abs(a-pred["long"][:,0])),h@(a-pred["long"][:,0]),flush=True)
        else:
            p = matrix(nu,g)@z
            pred[band] = p
            if sweep:
                assert list(values)==list(results)
            for key,v in zip(values,p.T):
                for label,obs in (("means",b),("native",full)):
                    results[key][label+"_delta"] = float(2.*(obs.logp(p[:,0])-obs.logp(v)))
    for k,v in results.items():
        print(k,np.round(list(v.values()),2),flush=True)
    np.savez(out.with_name("depths.npz"),**pred,names=list(results))
    out.with_name("effects.json").write_text(json.dumps(results,indent=2))
    out.write_text(json.dumps(dict(summary="Fixed-state MIRI line data, IP and illumination checks. Reduced sulfur oxidation above a pressure surface conserves atoms.",
             metrics={k:dict(value=v["long"],unit="ppm") for k,v in results.items()})))


if __name__=="__main__":
    run(*sys.argv[1:])
