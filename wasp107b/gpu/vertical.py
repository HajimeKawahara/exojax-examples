"""Smooth vertical modes after removing uniform abundances and limb nuisance parameters."""
import json
import os
from pathlib import Path

import jax
import numpy as np
from scipy.linalg import block_diag
from exojax.utils.information import orthramp_gaussian

from forecast import read
from model import GASES, SCALE
from observations import inputs, matched, means, total, Observation

GAS = GASES[:5]


def profiles(obs, atmospheric_jac, layers, tag):
    def wh(x):
        return obs.white(obs.observe(x))

    def project(jac, responses):
        values = orthramp_gaussian(np.zeros(len(jac)),jac[:,:10],responses,
                                   np.ones(len(jac)),gaussian_modes=jac[:,10:])
        assert int(values["rank"])==12
        r = np.asarray(values["normal_responses"])
        np.testing.assert_allclose((r*r).sum(0),values["q"],atol=1.e-11)
        return r

    design = wh(atmospheric_jac)*SCALE[:12]
    def source(gas, suffix):
        return wh(layers[f"{tag}_uniform_{gas}_{suffix}"])

    out = {}
    for i,gas in enumerate(GAS):
        j = source(gas,"response")
        fixed = design.copy()
        fixed[:,3+i] = j.sum(1)
        out[gas+"_opacity"] = project(fixed,j)
        out[gas] = source(gas,"coupled")
        np.testing.assert_allclose(out[gas].sum(1),design[:,3+i],atol=1.e-4)
    r = project(design,np.column_stack([out[gas] for gas in GAS]))
    for gas,response in zip(GAS,np.split(r,len(GAS),axis=1)):
        out[gas] = response
    return dict(**out,joint=r)


def information(pair,roots):
    f,g = [q.T@q for q in pair]
    delta = np.linalg.eigvalsh(g-f)
    assert delta.min()>-1.e-7*max(np.trace(g),1.)
    n = len(f)//len(roots[1.])
    row = {}
    for length,root in roots.items():
        a = block_diag(*([root]*n))
        stats = {}
        for label,q in zip(("means","columns"),(f,g)):
            e = np.maximum(np.linalg.eigvalsh(a.T@q@a)[::-1],0.)
            stats[label] = dict(s=np.sqrt(e[:6]).tolist(),
                                trace={str(sd):float(np.sum(e/(1./sd**2+e))) for sd in (.3,1.)})
        row[str(length)] = stats
    return row


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    layers = read("allLayers/kernels.npz")
    prior = {}
    x = np.log10(layers["pressure"])
    for length in (.5,1.,2.):
        v,u = np.linalg.eigh(np.exp(-.5*(np.subtract.outer(x,x)/length)**2))
        prior[length] = u*np.sqrt(np.maximum(v,0.))
    g = inputs()
    rows,metrics = {},{}
    for noise,frac in (("correlated",0.),("correlated",.99),("formal",0.),("broad",0.)):
        c = total(g,noise)
        b,m = matched(g,frac)
        designs = means(g,c,b),Observation(np.zeros(len(m)),c,g["wave"],mask=m)
        for tag in ("isoMeans","isoNative"):
            key = tag+"_"+("strict" if frac else noise)
            jac = read(tag+"/fits.npz")["uniform_native_jac"]
            a,r = [profiles(obs,jac,layers,tag) for obs in designs]
            rows[key] = {gas:information((a[gas],r[gas]),prior) for gas in a}
            for label,v in rows[key]["joint"]["1.0"].items():
                print(key,label,v,flush=True)
                metrics[key+"_"+label] = dict(value=v["trace"]["0.3"],unit="effective profile modes")
    dest.with_name("resolution.json").write_text(json.dumps(rows,indent=2))
    dest.write_text(json.dumps(dict(summary="Local response of smooth vertical profiles after OrthRAMP nuisance projection.",
                                    metrics=metrics)))


if __name__=="__main__":
    run()
