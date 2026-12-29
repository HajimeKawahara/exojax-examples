"""Boundary-aware local omission tests and multiplicity adjustment for the physical refits."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np

from criteria import rate
from exojax.utils.information import orthramp
from forecast import read
from isotopes import load_iso
from model import NAMES, SCALE, START, GASES
from observations import Observation, inputs, means, total
from power import interval_sample
from retrieval import Fit

N = 250000


def holm(p):
    order = np.argsort(p)
    raw = np.asarray(p)[order]
    adjusted = np.minimum(1.,np.maximum.accumulate(raw*np.arange(len(p),0,-1)))
    return adjusted[np.argsort(order)]


def calibrated(obs,sol,delta,spectra,rng):
    # Exact projection over the refitted null tangent and both constraints.
    # A nonnegative free amplitude on each secant conservatively extends
    # the finite grid of abundances beyond its own physical prediction.
    r = np.r_[obs.residual(sol.y),(sol.p[10:12]-START[10:12])/SCALE[10:12],0.]
    np.testing.assert_allclose(r@r,sol.cost,atol=1.e-4,rtol=0.)
    proposals = obs.white(obs.observe(spectra-sol.y[:,None]))
    a = np.vstack([proposals,np.zeros((3,proposals.shape[1]))])
    h = orthramp(r,sol.jac*SCALE[sol.free],a,np.ones_like(r),nonnegative=True)
    b = np.array(h["normal_responses"])
    q = np.linalg.norm(b,axis=0)
    good = q>max(1.e-6,max(q)*1.e-8)
    u = b[:,good]/q[good]
    z = u.T@r
    np.testing.assert_allclose(z,np.asarray(h["z"])[good],atol=3.e-5)
    sims = interval_sample(u.T@u,N,rng)
    peak = np.maximum(sims.max(1),0.)**2
    local = max(0.,float(z.max()))**2
    conservative = max(0.,min(delta,local))
    return dict(improvement=float(delta),score=local,statistic=conservative,
                rank=int(h["rank"]),directions=int(good.sum()),
                local_tail=rate(peak>=local),refit_reference_tail=rate(peak>=delta),
                tail=rate(peak>=conservative),critical99=np.quantile(peak,.99),
                critical_holm_first=np.quantile(peak,1.-.01/8.))


def scan(obs,data,engine,retries=None,prefix=""):
    def solution(key):
        original = Fit.read(data,key)
        if retries is None:
            return original
        return min(original,Fit.read(retries,prefix+key),key=lambda fit:fit.cost)
    best = solution("uniform")
    f = data["uniform_f"]
    rng = np.random.default_rng(107537)
    result,outputs = {},{}
    for name in (*GASES,"cloud"):
        field = "clear" if name=="cloud" else "no"+name
        index = 2 if name=="cloud" else NAMES.index(name)
        values = np.linspace(-10.,-1.7,24) if name=="cloud" else np.linspace(-12.,-.6,26)
        item = solution(field)
        p = item.p.copy()
        spectra = []
        for val in values:
            p[index] = val
            if np.sum(10.**p[3:10])<=.75:
                spectra.append(np.asarray(engine(p,f)))
        outputs[name] = np.stack(spectra).T
        r = calibrated(obs,item,item.cost-best.cost,outputs[name],rng)
        result[name] = r
        print(name,round(r["improvement"],3),round(r["score"],3),r["tail"],flush=True)
    for bound in ("estimate","lo","hi"):
        adjusted = holm([v["tail"][bound] for v in result.values()])
        for row,a in zip(result.values(),adjusted):
            row["holm_"+bound] = a
    return result,outputs


def run(source,released="means"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    _,_,_,fn = load_iso()
    engine = jax.jit(fn)
    data = read(source+"/fits.npz")
    if source=="minimumAudit":
        result,outputs = {},{}
        for name in ("Means","Native","All"):
            obs = (means(g,c) if name=="Means" else
                   Observation(np.load("work/gpu/score/released.npy"),c,g["wave"],
                               mask=g["use"] if name=="Native" else None))
            prefix = name+"_"
            tests,secants = scan(obs,read("iso"+name+"/fits.npz"),engine,data,prefix)
            result.update({prefix+k:v for k,v in tests.items()})
            outputs.update({prefix+k:v for k,v in secants.items()})
    else:
        obs = means(g,c) if released=="means" else Observation(np.load("work/gpu/"+released+"/released.npy"),
                                                              c,g["wave"],mask=g["use"])
        result,outputs = scan(obs,data,engine)
    np.savez(dest.with_name("secants.npz"),**outputs)
    dest.with_name("tests.json").write_text(json.dumps(result,indent=2))
    metrics = {k:dict(value=float(v["holm_hi"]),unit="probability") for k,v in result.items()}
    dest.write_text(json.dumps(dict(summary="Refit gains compared with an OrthRAMP null scan. Require separate nonlinear and out-of-block checks.",
                                  metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
