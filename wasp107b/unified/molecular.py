"""Line contrasts with all 528 means fixed. Use an atmosphere fit without them."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from carbon import Sulfur
from detector import sample
from exact import Mass
from family import hypothesis, observation
from forecast import smooth_control
from isotopes import partition
from linecheck import check
from model import atmosphere, composition
from opacity import GASES
from passbands import U, ROOT, layout, arrays
from planet import matrix, manifest, read_op
import retrieval
from solve import STEP, best, contamination
from observations import total, matched

NAMES = (*GASES[:7],"CS2")


def band(engine,b,state,lines,mass,profile=None):
    """Standard ExoJAX transit depths. Turn off selected absorbers at fixed bulk."""
    job = engine.jobs[b]
    book = manifest(job,"grid")
    art = engine.arts[b]
    masses = jnp.array([book["files"][k]["mass"] for k in NAMES[:7]])
    trans = atmosphere(art,[Mass(m) for m in masses],gradient=bool(engine.slope))
    f = engine.uniform if profile is None else profile
    with ThreadPoolExecutor(4) as pool:
        xs = tuple(pool.map(lambda k:matrix(job,k,state[1],book.get("storage",np.float64)),GASES))
    @jax.jit
    def evaluate(p,switch,tables,trace,layers,curve):
        carbon = None
        if isinstance(curve,dict):
            assert layers is None
            curve,carbon = curve["profile"],curve["carbon"]
        if layers is None:
            gas = jnp.full(len(art.pressure),10.**p[22])
            if len(curve)==8:
                gas,curve = gas*curve[7],curve[:7]
            bulk = composition(jnp.vstack((10.**p[3:10,None]*curve,gas)),jnp.r_[masses,mass])
        else:
            mix,bulk = layers
            curve,gas = mix[:7],mix[7]
            p = p.at[3:10].set(0.)
        main,minor,_ = partition(p,curve,jnp.ones(2),masses,bulk)
        if carbon is not None:
            # Same ExoDepot weights as Planet.model, evaluated one band at a time.
            main = main.at[2].set(curve[2]*carbon[0,0]).at[1].set(curve[1]*carbon[1,0])
            rare = 10.**p[5]*curve[2]*carbon[0,1]
            minor = (rare,minor[1],minor[2]*carbon[1,1],*minor[3:])
        more = [(s,v*switch[i]) for s,v,i in zip(tables[7:],minor,(2,2,1,1,1),strict=True)]
        more.append((trace,gas*switch[7]))
        return trans(p[:15],main*switch[:7,None],tables[:7],tuple(more),bulk)
    def predict(on,point=state,layers=None,curve=None):
        if layers is None:
            assert point[20]<-20 and not point[21]
        return np.asarray(evaluate(point,jnp.asarray(on),xs,lines[b][0],layers,f if curve is None else curve))
    return predict


def sample_band(fn,ops):
    masks = np.vstack((np.ones(8),1.-np.eye(8)))
    result = {}
    for i,mask in enumerate(masks):
        y = jnp.asarray(fn(mask))
        for ix,start,w in ops:
            result.setdefault(tuple(map(int,ix)),[]).append(np.asarray(sample(start,w,y)))
    return result


def responses(engine,p,profile=None,temp=3400,ip="uIP"):
    lines,mass = engine.traces(p[1],["CS2"])
    info = manifest(ip,"ip")
    y = np.full((len(layout()[1]),9),np.nan)
    for b,key in enumerate(("mid","short","long")):
        fn = band(engine,b,p,lines,mass,profile)
        groups = sample_band(fn,read_op(info,key))
        for ix,rows in groups.items():
            y[list(ix)] = np.array(rows).T
        del fn
    assert np.isfinite(y).all()
    return y*contamination(p,temp)[:,None]


def run(job="uCSsamp",key="pMeansCS2",tag="CS2",view="pMeans"):
    dest = Path(os.environ["MCEG_RESULT"])
    g,y,_,_ = arrays()
    engine = Sulfur()
    sol = best(job,key)
    cfg,f = hypothesis(engine,tag,3400)
    assert cfg.trace=="CS2" and not cfg.pair
    z = responses(engine,sol.p,f)
    np.testing.assert_allclose(z[:,0],sol.y,rtol=0.,atol=1.e-5)
    ix = layout()[0]["G395H"]
    raw = z[ix,:1]-z[ix,1:]
    signal = raw-smooth_control(g,raw)
    np.testing.assert_allclose(g["b"]@signal,0.,atol=1.e-7)
    # Propagate the mean-fit directions into the conditional residual.
    retrieval.SCALE = STEP
    t,free = sol.p[1],sol.free
    tables = engine.load(t)
    fn = cfg.forward(engine,tables,t,f)
    jac = retrieval.jacobian(fn,sol.p,free)[ix]*STEP[free]
    design = sol.jac[:-1]*STEP[free]
    obs = observation(view)
    with np.load(U/job/"fits.npz") as archive:
        sub = json.loads((U/job/"scores.json").read_text())
        knots = sorted(int(k.split("_")[-1]) for k in sub if k.rsplit("_",1)[0]==key)
        if len(knots)>1:
            a,b = [f"{key}_{q:g}" for q in (max([q for q in knots if q<t],default=t),
                                              min([q for q in knots if q>t],default=t))]
            def residual(k):
                return np.r_[obs.residual(archive[k+"_y"]),np.asarray(sub[k]["p"])[10:12]/STEP[10:12]]
            design = np.column_stack([design,residual(b)-residual(a)])
            jac = np.column_stack([jac,archive[b+"_y"][ix]-archive[a+"_y"][ix]])
    _,s,vt = np.linalg.svd(design,full_matrices=False)
    keep = s>s[0]*1.e-8
    prior = jac@(vt[keep].T/s[keep])
    cal = np.load(ROOT/"calibrated/calibration.npz")
    nuisance = np.column_stack([cal[a][:,0]-cal[b][:,0] for a,b in
                    (("plus","minus"),("red","blue"),("wide","narrow"),("cool","hot"))])
    result = {}
    for name in ("matched","fixed","strict","broad","red","formal"):
        c = total(g,name if name in ("broad","formal") else "correlated")
        mask = matched(g,.99)[1] if name=="strict" else g["use"].copy()
        if name=="red":
            mask &= g["wave"]>=4.5
        r = check(g,c,y,sol.y[ix],nuisance,prior if name!="fixed" else prior[:,:0],
                  signal,mask,scan=name=="matched",names=NAMES)
        result[name] = r
    np.savez(dest.with_name("spectra.npz"),predictions=z,signals=signal,names=list(NAMES),prior=prior)
    dest.with_name("molecular.json").write_text(json.dumps(result,allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Gas knockout predictions, fixed geometry. Conditional placebo shifts with competing shapes and local mean-fit uncertainty. Exploratory.")))


if __name__=="__main__":
    run(*sys.argv[1:])
