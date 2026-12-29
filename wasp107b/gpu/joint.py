"""Common atmosphere on released visits. Each observed exposure enters once."""
import gc
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from detector import sample, response
from exact import Mass, SPECIES, profiles
from expand import teacher_for
from forecast import ROOT, read
from grid import geometry, teacher, wavenumber_grid
from hitran import ranges
from instruments import project
from isotopes import MINOR, partition, line_model
from model import atmosphere, LOW, HIGH
from observations import inputs, means, total, Observation
from other import stellar
from retrieval import fit, forward, output_metrics
from transfer import tables
from transport import continuum, kernels
from visits import BANDS

LIMITS = {"mid":(1860.,3700.),**ranges}


def released():
    # Exploratory refitting is independent of the sign or control outcome.
    # Use parsed primaries only. A different reduction can replace, never add.
    return {k:a for k in BANDS for label,_,a in tables(k) if label=="primary"}


class Joint:
    def __init__(self,g,y,data,case):
        assert case in ("means","columns","all","level","correlated")
        c = total(g,"correlated")
        obs = means(g,c) if case=="means" else Observation(y,c,g["wave"],mask=None if case=="all" else g["use"])
        self.obs = {"G395H":obs}
        self.remove = {}
        self.cuts = [len(y)]
        self.df = {"G395H":len(obs.data)}
        for k,(edges,depth,e) in data.items():
            sigma = kernels(e)["correlated" if case=="correlated" else "reported"]
            w = edges.mean(0)
            d = Observation(depth,sigma,w)
            v = d.white(continuum(w,0 if case=="level" else BANDS[k][2]))
            self.obs[k] = d
            self.remove[k] = np.linalg.qr(v)[0]
            self.df[k] = len(w)-v.shape[1]
            self.cuts.append(len(w))
        self.data = np.concatenate([obs.data for obs in self.obs.values()])

    def parts(self,y,residual=False):
        for (k,obs),v in zip(self.obs.items(),np.split(y,np.cumsum(self.cuts)[:-1])):
            r = obs.residual(v) if residual else obs.white(obs.observe(v))
            if k in self.remove:
                x = self.remove[k]
                r = r-x@(x.T@r)
            yield k,r

    def residual(self,y):
        return np.concatenate([v for _,v in self.parts(y,True)])

    def costs(self,y):
        return {k:float(z@z) for k,z in self.parts(y,True)}


def optics(nu,band,g,data):
    # Sample directly in the reported intervals, with no overlap approximation.
    operators = []
    if band=="mid":
        operators.append((np.arange(len(g["wave"])),*response(nu,g)))
    n = len(g["wave"])
    for k,(edges,y,_) in data.items():
        w = edges.mean(0)
        keep = np.where(w<2.81,"short",np.where(w<5.2,"mid","long"))==band
        if keep.any():
            if k=="SOSS":
                power = np.full(len(w),700.)
            elif k=="MIRI":
                power = np.minimum(160.,40.+24.*(w-5.))
            else:
                power = np.polyval([3.35,-41.9,95.5,536.,-240.],w)
            light = stellar(4400) if k!="MIRI" else (np.array([4.,14.]),np.ones(2))
            span = ((edges[1]-edges[0])*power/w)[keep]
            order = max(40 if k.startswith("F") else 12,int(np.ceil(6.*max(span))))
            a,b = project(nu,None,edges[:,keep],power[keep],order=order,
                          illumination=light,smear=k!="MIRI")
            operators.append((np.flatnonzero(keep)+n,a,b))
        n += len(y)
    return operators


def compile_grid(temps,g,data,nx=1048576,nl=48,attach=None,slope=0.,additional=()):
    """Construct direct PreMODIT matrices on CUDA. Hold inactive temperatures in RAM."""
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    clock = time.monotonic()
    tables = {t:[] for t in temps}
    functions,order = [],[]
    for band,limits in LIMITS.items():
        nu = wavenumber_grid(*limits,nx,xsmode="premodit")[0]
        op = optics(nu,band,g,data)
        if not op:
            continue
        order.extend(x[0] for x in op)
        art = geometry(nu,nl)
        art.change_temperature_range(300.,1000.)
        thermal = {t:art.powerlaw_temperature(t*1000.**slope,slope) if slope
                   else jnp.full_like(art.pressure,t) for t in temps}
        create = teacher_for(band) if band!="mid" else lambda k,a:(line_model if k in MINOR else teacher)(k,a)
        masses = []
        for gas in (*SPECIES,*MINOR,*additional):
            if gas in additional:
                from grid import snapshot, OpaPremodit
                snap = snapshot(gas,*limits,path=ROOT/"additionalLines"/(gas+".npz"))
                opa = OpaPremodit.from_snapshot(snap,nu,auto_trange=(300.,1000.),diffmode=1,
                      broadening_resolution=dict(mode="single",value=None),profile_kernel="real_space")
            else:
                opa = create(gas,nu)
            if gas in SPECIES or gas in additional:
                masses.append(opa.molmass)
            for t in temps:
                xs = np.array(opa.xsmatrix(thermal[t],art.pressure))
                assert np.isfinite(xs).all()
                tables[t].append(xs)
            print(band,gas,"grid",round(time.monotonic()-clock,1),flush=True)
            del opa
            gc.collect()
        phys = atmosphere(art,[Mass(v) for v in masses[:7]],gradient=bool(slope))
        if attach is not None:
            phys = attach(art,phys)
        functions.append((phys,jnp.array(masses),[(jnp.asarray(a),jnp.asarray(b)) for _,a,b in op]))
    ix = np.concatenate(order)
    np.testing.assert_array_equal(np.sort(ix),np.arange(len(g["wave"])+sum(len(d[1]) for d in data.values())))
    reorder = jnp.array(np.argsort(ix))

    @jax.jit
    def combined(p,f,tabs,background=None,trace=None):
        vectors = []
        for trans,masses,operators in functions:
            main,extra,bulk = partition(p,f,jnp.ones(2),masses[:7],background)
            if additional:
                from model import composition
                vmr = jnp.broadcast_to(trace[:,None],(len(additional),f.shape[1]))
                bulk = composition(jnp.vstack((10.**p[3:10,None]*f,vmr)),masses)
                extra += tuple(vmr)
            count = 12+len(additional)
            xs,tabs = tabs[:count],tabs[count:]
            spectrum = trans(p,main,xs[:7],tuple(zip(xs[7:],extra)),bulk)
            vectors.extend(sample(a,w,spectrum) for a,w in operators)
        return jnp.concatenate(vectors)[reorder]

    return tables,combined,np.asarray(art.pressure)


def layer_profile(pressure,pc,tag):
    from retrieval import factors,index
    gas = tag[:3]
    if tag==gas+"sector":
        return factors(pressure),factors(pressure,gas,"poor")
    for prefix in (gas+"loss",gas+"upper"):
        if tag.startswith(prefix):
            f = factors(pressure,gas,"step",pc*float(tag[len(prefix):]))
            if prefix==gas+"upper":
                f[index(gas)] = 1.01-f[index(gas)]
            return f,None
    raise ValueError(tag)


def partial_cloud(fn):
    # Use the otherwise fixed cloud pressure exponent as the clear area.
    def mix(p):
        q = p.copy()
        q[13] = 0.
        cloudy = fn(q)
        q[2] = -30.
        return (1.-p[13])*cloudy+p[13]*fn(q)
    return mix


def run(grid,scenarios,seed="",slope="0"):
    dest = Path(os.environ["MCEG_RESULT"])
    g,y,data = inputs(),np.load(ROOT/"score/released.npy"),released()
    refs = read("isoNative/fits.npz")
    start = read(seed+"/fits.npz") if seed else {}
    cases = [x.split("-") for x in scenarios.split(",")]
    obs = {k:Joint(g,y,data,k) for k in set(x[0] for x in cases)}
    temps = list(map(int,grid.split(",")))
    slope = float(slope)
    tables,predict,pressure = compile_grid(temps,g,data,slope=slope)
    np.testing.assert_allclose(pressure,refs["pressure"])
    values,results,details = {},{},{}
    warm = {}
    for t in temps:
        xs = tuple(map(jnp.asarray,tables.pop(t)))
        for case,tag in cases:
            key = case+"_"+tag
            layered = tag.startswith(("SO2","H2O"))
            model = "uniform" if tag in ("grey","partial","settled") or layered else tag
            label = key+"_"+str(t)
            pc = float(refs["cloud_bar"])
            f,other = layer_profile(pressure,pc,tag) if layered else profiles(pressure,pc,model)
            fn = forward(lambda q,a,grid=xs:predict(q,a,grid),f,other)
            free = [int(k) for k in refs[model+"_free"] if k!=1]
            if tag not in ("grey","clear"):
                free.append(14)
            high = HIGH.copy()
            if tag in ("partial","settled"):
                free.append(13)
            if tag=="partial":
                fn = partial_cloud(fn)
                high[13] = .9
            if model=="COcap":
                high[5] = np.log10(.02)
            p = refs[model+"_p"].copy()
            # Reuse the closest common composition on the free coordinates.
            # Keep fixed coordinates (including grey opacity) at their model values.
            source = warm.get(key,start.get(key+"_best",start.get(case+"_uniform_best",p)))
            p[free] = source[free]
            active = [i for i in free if 3<=i<10]
            p[active] = np.maximum(p[active],-8.)
            p[1],p[12] = t,slope
            if tag in ("partial","settled") and p[13]==0.:
                p[13] = .06 if tag=="partial" else .5
            sol = fit(obs[case],fn,p,free,name=label,bounds=(LOW,high))
            if not sol.status or seed:
                p = refs[model+"_p"].copy()
                p[active] = np.maximum(p[active],-8.)
                if tag.startswith("SO2"):
                    p[7] += 1.
                if tag.startswith("H2O"):
                    p[3] += .5
                if tag in ("partial","settled"):
                    p[13] = .28 if tag=="partial" else 2.
                p[1],p[12] = t,slope
                alt = fit(obs[case],fn,p,free,name=label+"_second",bounds=(LOW,high))
                values[label+"_spread"] = abs(sol.cost-alt.cost)
                if alt.cost<sol.cost:
                    sol = alt
            if not sol.status:
                sol = fit(obs[case],fn,sol.p,free,name=label+"_retry",bounds=(LOW,high))
            warm[key] = sol.p
            sol.pack(values,label)
            results[label] = sol
            chi = obs[case].costs(sol.y)
            np.testing.assert_allclose(sum(chi.values()),sol.chi)
            details[label] = dict(cost=sol.cost,chi=chi,df=obs[case].df,free=len(free),status=int(sol.status))
            best = min((v for k,v in results.items() if k.startswith(key+"_")),key=lambda v:v.cost)
            values[key+"_best"] = best.p
            np.savez(dest.with_name("fits.npz"),**values)
            dest.with_name("visits.json").write_text(json.dumps(details,indent=2))
        del fn,xs
    dest.write_text(json.dumps(dict(summary="Exploratory shared atmosphere with direct ExoJAX cross sections. Check grid, absolute fit and per-visit residuals.",
                                   metrics=output_metrics(results))))


if __name__=="__main__":
    run(*sys.argv[1:])
