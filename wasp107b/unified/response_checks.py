"""Check SOSS and MIRI sampling, subchannel stellar correction and nightside flux."""
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np
from exojax.rt.planck import piB

from carbon import Sulfur
from diagnose import deleted_blocks
from family import hypothesis
from instruments import project
from molecular import band
from other import stellar
from passbands import U, Sample, arrays, VISITS
from solve import best

WINDOWS = {"SOSS":[(1.61,1.74),(1.15,1.25)],
           "MIRI":[(6.30,6.85),(7.26,7.38),(11.2,12.)]}


def states(engine,j,items):
    for item in items:
        job,key,tag = item.split("/")
        sol = best(job,key)
        p = sol.p
        cfg,profile = hypothesis(engine,tag,3400)
        assert cfg.trace=="CS2" and not cfg.pair
        lines,mass = engine.traces(p[1],["CS2"])
        fn = band(engine,j,p,lines,mass,profile)
        yield sol,fn(np.ones(8))
        del fn,lines


def check(engine,items,k):
    j = 2 if k=="MIRI" else 1
    nu = np.asarray(engine.arts[j].nu_grid)
    obs = Sample(level="poly",subset=[k])
    v,x = obs.obs[k],obs.design[k]
    cells = [np.flatnonzero((v.wave>=a)&(v.wave<=b)) for a,b in WINDOWS[k]]
    light = np.load(U/"uStar/light.npz")
    def curve(t):
        return light["w"+str(t)],light["f"+str(t)]
    def flux(t):
        return np.interp(1.e4/nu,*curve(t))
    c = flux(3400)/flux(4400)-1.
    sols,planets = zip(*states(engine,j,items))
    # Generous uniform brightness estimates. Use area ratio 0.022.
    dilution = [np.asarray(.022*piB(float(t),jnp.asarray(nu))/piB(4400.,jnp.asarray(nu))) for t in (600,1000)]
    columns = np.column_stack([c,*planets,*(c*q for q in planets),*dilution])
    e = arrays()[-1][k][0]
    w = e.mean(0)
    width = e[1]-e[0]
    power = np.minimum(160.,40.+24.*(w-5.)) if j==2 else np.full(len(w),700.)
    illumination = curve(4400) if j==2 else stellar(4400)
    order = max(20,int(np.ceil(6.*max(width*power/w))))
    cases = [("base",0,1,1),("wide",0,.85,1),("narrow",0,1.15,1),
             ("thin",0,1.,.8),("thick",0,1.,1.2)]
    cases.extend((str(a),a,1.,1.) for a in [-.5,-.25,-.1,.1,.25,.5])
    rows = {item:{} for item in items}
    for label,shift,ip,size in cases:
        edges = w+(e-w)*size+shift*width
        values = project(nu,columns,edges,ip*power,order=order,illumination=illumination,smear=j!=2)
        for i,(item,s) in enumerate(zip(items,sols)):
            frac = s.p[15+VISITS.index(k)]
            den = 1.+max(frac,0.)*values[:,0]
            quiet = values[:,1+i]
            model = quiet*(1.-min(frac,0.)*values[:,0])/den
            if label=="base":
                np.testing.assert_allclose(model,s.y[obs.ix[k]],rtol=0.,atol=1.e-5)
            exact = (quiet-min(frac,0.)*values[:,1+len(items)+i])/den
            def measure(z):
                a = v.data-v.observe(z)
                r = v.white(a)
                b = obs.remove[k]
                r -= b@(b.T@r)
                errors = deleted_blocks(a,x,v.L,cells)
                p = []
                for pred in errors:
                    weight = np.linalg.solve(pred.covariance,np.ones(len(pred.error)))
                    p.append([pred.chi2,weight@pred.error/np.sqrt(weight.sum())])
                return dict(q=r@r,windows=p)
            value = measure(exact)
            value.update(change=np.max(abs(exact-s.y[obs.ix[k]])),subchannel=np.max(abs(exact-model)))
            if label=="base":
                for t,column in zip((600,1000),values.T[-2:]):
                    diluted = exact/(1.+column)
                    value[str(t)] = dict(**measure(diluted),max_ppm=np.max(abs(diluted-exact)))
            rows[item][label] = value
        print(k,label,np.round([rows[q][label]["q"] for q in rows],2),flush=True)
    return rows


def main(*items):
    out = Path(os.environ["MCEG_RESULT"])
    engine = Sulfur()
    result = {}
    for k in ("SOSS","MIRI"):
        result[k] = check(engine,items,k)
        out.with_name("checks.json").write_text(json.dumps(result))
    out.write_text(json.dumps(dict(summary="Perturb instrument widths and wavelength scale, place stellar mixing inside channel integration and estimate thermal dilution with ExoJAX. Refit continua only.")))


if __name__=="__main__":
    main(*sys.argv[1:])
