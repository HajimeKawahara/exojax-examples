"""Local vertical information with the other four transits held in the fit."""
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np
from orthramp import factorize

from errors import selected
from marginal import Atmosphere
from model import composition
from opacity import GASES
from passbands import U, ROOT, layout
from planet import manifest
import retrieval
from solve import best, contamination, STEP
from strata import INDEX, NAMES, pattern
from vertical import information

KEY = "CS2+loss285+limited"
REF = dict(mix=("uCrossLaw","noiseMix-full"+KEY),means=("uEdgeView","noiseEdge-means"+KEY),
           published=("uMixPairs","noiseMix-full"+KEY+"+fixNEMESIS"))
FREE = [0,*range(2,12),*range(14,20),22]
GASES_USED = ["H2O","CO2","CO","CH4","SO2","CS2"]
CUTS = dict(CO=[("G395H",4.52,4.82),("G395H",4.82,5.)],
            CH4=[("G395H",3.05,3.28),("G395H",3.28,3.36),("MIRI",7.1,8.3)],
            CS2=[("G395H",4.52,4.82),("MIRI",6.3,6.85)])


def quantiles(j,gas,pressure):
    group,wave = layout()
    summary = {}
    for key,lo,hi in CUTS[gas]:
        ix = group[key]
        a = j[ix][(wave[ix]>=lo)&(wave[ix]<hi)].sum(0)
        a /= a.sum()
        v = np.interp([.1,.5,.9],np.cumsum(a)-.5*a,np.log10(pressure))
        summary[f"{key}_{lo}"] = (10.**v).tolist()
    return summary


def make(*states):
    out = Path(os.environ["MCEG_RESULT"])
    atm = Atmosphere(limit=1)
    engine = atm.engine
    pressure = engine.pressure
    archive,checks = dict(pressure=pressure),{}
    planets = {k:best(*REF[k]) for k in states}
    for t in (480,545):
        atm.load.cache_clear()
        for k,s in planets.items():
            p = s.p.copy()
            assert p[1]==510.
            p[1] = t
            archive[k+str(t)] = np.asarray(atm(p))*contamination(p,3400)
    atm.load.cache_clear()
    tables,lines,mass = atm.load(510)
    record = manifest("uMidGrid","grid")["files"]
    masses = jnp.concatenate((jnp.array([record[g]["mass"] for g in GASES[:7]]),mass))
    base = pattern(pressure,"base")
    retrieval.SCALE = STEP
    for key,sol in planets.items():
        p = sol.p
        background = composition(10.**p[INDEX,None]*base,masses)
        def model(p,f=base,bg=None):
            extra = lines,10.**p[22]*jnp.asarray(f[7:]),mass
            y = engine.model(p[:15],jnp.asarray(f[:7]),tables,extra,background=bg)
            return np.asarray(y)*contamination(p,3400)
        np.testing.assert_allclose(model(p),sol.y,atol=1.e-5,rtol=0.)
        np.testing.assert_allclose(model(p,base,background),sol.y,atol=1.e-5,rtol=0.)
        jac = retrieval.jacobian(model,p,FREE)
        archive[key+"_jac"] = jac
        checks[key] = {}
        for gas in GASES_USED:
            i = NAMES.index(gas)
            def layers(bg=None):
                def change(v):
                    f = base.copy()
                    f[i] *= 10.**v
                    return model(p,f,bg)
                return np.column_stack([(change(h)-change(-h))/.002 for h in np.eye(len(pressure))*.001])
            j = layers()
            error = np.max(abs(j.sum(1)-jac[:,FREE.index(INDEX[i])]))
            assert error<.01,error
            archive[key+"_"+gas] = j
            checks[key][gas] = row = dict(error=float(error))
            if gas in CUTS:
                x = layers(background)
                assert x.min()>-1.e-5
                row["pressure"] = quantiles(np.maximum(x,0.),gas,pressure)
            print(key,gas,round(error,7),flush=True)
    np.savez(out.with_name("layers.npz"),**archive)
    out.with_name("checks.json").write_text(json.dumps(checks))
    out.write_text(json.dumps(dict(summary="Log-abundance layer responses in the shared atmosphere. Fixed-bulk pressure ranges are opacity responses only.")))


def projections(job):
    out = Path(os.environ["MCEG_RESULT"])
    data = dict(np.load(U/job/"layers.npz"))
    cal = np.load(ROOT/"calibrated/calibration.npz")
    ip = np.column_stack([cal[a][:,0]-cal[b][:,0] for a,b in
                         (("plus","minus"),("red","blue"),("wide","narrow"),("cool","hot"))])
    x = np.log10(data["pressure"])
    roots = {}
    for d in (.5,1.,2.):
        s,v = np.linalg.eigh(np.exp(-.5*(np.subtract.outer(x,x)/d)**2))
        roots[d] = v*np.sqrt(np.maximum(s,0.))
    report = {}
    for key in REF:
        if key+"_jac" not in data:
            continue
        jac = data[key+"_jac"]*STEP[FREE]
        jac = np.column_stack([jac,data[key+"545"]-data[key+"480"]])
        kernel = np.column_stack([data[key+"_"+gas] for gas in GASES_USED])
        for law in ("Mix","Transfer"):
            inputs = {}
            for sample in ("means","native"):
                obs = selected(law+"-"+sample)
                def white(y):
                    return obs.white(obs.observe(y))
                m = white(jac)
                priors = np.zeros((2,m.shape[1]))
                priors[0,FREE.index(10)],priors[1,FREE.index(11)] = 1.,1.
                m = np.vstack([m,priors])
                j = np.pad(white(kernel),((0,2),(0,0)))
                nuisance = np.zeros((len(m),ip.shape[1]))
                g = obs.obs["G395H"]
                nuisance[obs.rows["G395H"]] = g.white(g.observe(ip))
                for label,z in (("main",m),("modes",np.column_stack([m,nuisance]))):
                    op = factorize(z,noise_std=np.ones(len(m)))
                    r = np.asarray(op.apply(j))
                    inputs.setdefault(label,[]).append((r,int(op.rank)))
            for label,pair in inputs.items():
                responses = [dict(zip(GASES_USED,np.split(r,len(GASES_USED),axis=1)),joint=r) for r,_ in pair]
                result = {g:information([v[g] for v in responses],roots) for g in responses[0]}
                report[key+"-"+law+"-"+label] = dict(ranks=[k for _,k in pair],estimates=result)
                print(key,law,label,[q["trace"]["0.3"] for q in result["joint"]["1.0"].values()],flush=True)
    out.with_name("information.json").write_text(json.dumps(report))
    out.write_text(json.dumps(dict(summary="Additional smooth profile information at native sampling after OrthRAMP projection. Linear sensitivities require nonlinear checks.")))


if __name__=="__main__":
    (make if sys.argv[1]=="make" else projections)(*sys.argv[2:])
