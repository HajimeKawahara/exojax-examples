"""Predict one line measurement given every other matched coordinate."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import log_ndtr, logsumexp

from band_forecast import estimate, summarize
from detail import conditional
from methods.posterior_direction.direction import delete_direction
from native import stellar
from odds_table import read, U
from orthogonal import clean, line_pairs
from pair_noise import shifted


def scalar(delta,joint,pi):
    z = delta.ravel()
    result = delete_direction(z,np.ones_like(z),joint.ravel())
    train = result.log_weights.reshape(delta.shape)
    def stars(w):
        return logsumexp(w,axis=1)
    mass = np.stack([stars(joint),stars(train),stars(train+log_ndtr(delta)),
                     stars(train+log_ndtr(-delta))],axis=1)
    m,cov = estimate(mass+np.log(pi[:,None]),pi)
    t = summarize(m)
    j = 2+np.argmin(t.log_z[2:])
    np.testing.assert_allclose(t.log_z[j]+np.log(2.),result.log_two_sided,atol=1.e-9,rtol=0.)
    keep = [0,1,j]
    ess = t.ess[keep].min()
    peak = t.peak[keep].max()
    err = np.sqrt(np.diag(cov)[keep].max())
    return dict(p=np.exp(result.log_two_sided),error=result.error,logp=result.log_density,
                ess=ess,peak=peak,sd=err,ok=bool(ess>=100 and peak<.1 and err<.1))


def run(*sources):
    dest = Path(os.environ["MCEG_RESULT"])
    plane = read("uPlaneDense","plane")["samples"]
    with (U/"uTableAll/integrals.csv").open() as f:
        old = {(r["source"],r["view"]):float(r["log_z"]) for r in csv.DictReader(f)}
    obs,op = conditional()
    names,V,c,*_ = clean(obs,op)
    keys,W = line_pairs(obs,names,V,c)
    which = ["H2OOnly","CH4Only","COOnly","CS2Only","H2O-CH4","H2O+CH4"]
    if sources[0]=="carbon":
        which = ["H2O-CH4","CO-CH4"]
        sources = sources[1:]
    W = W[[keys.index(k) for k in which]]
    np.testing.assert_allclose(W@obs.cov@op.bins.T,0.,atol=1.e-7)
    np.testing.assert_allclose((W@obs.cov@op.T.T)@op.T,W,atol=1.e-9,rtol=0.)
    records = {}
    for item in sources:
        src,atoms = item.split(",")
        model = read(src,"reference")["model"]
        y,lw,pi = shifted(src,atoms)
        labels = ["Edge"] if atoms=="focused" else ["Mix","Transfer","Edge"]
        data = {}
        for order in (96,192):
            lp,pred = stellar(y,obs,op,W,order)
            weight = lp[:,:,0]-logsumexp(lp[:,:,1],axis=1)[:,None]
            for label,w in zip(labels,lw.T,strict=True):
                joint = weight+w[:,None]
                joint -= logsumexp(joint)
                for i,k in enumerate(which):
                    r = scalar(W[i]@obs.data-pred[:,:,i],joint,pi)
                    prev = data.setdefault(label,{}).get(k)
                    if prev:
                        r["dp"] = abs(r["p"]-prev["p"])
                        r["dlogp"] = abs(r["logp"]-prev["logp"])
                        assert r["dp"]<1.e-5 and r["dlogp"]<.001 and prev["ok"]==r["ok"]
                    check = (src,label+"-Clean/remove_"+k)
                    if check in old:
                        expected = old[src,label+"-native"]-old[check]
                        np.testing.assert_allclose(r["logp"],expected,atol=1.e-6,rtol=0.)
                    bank = plane[label].get(model,{}).get(src)
                    omit = {"H2O-CH4":"outside+H2O+CH4","H2O+CH4":"outside+H2O-CH4",
                            "CH4Only":"drop"}.get(k)
                    if bank and omit:
                        expected = bank["outside+both"][0]-bank[omit][0]-.5*np.log(2*np.pi)
                        np.testing.assert_allclose(r["logp"],expected,atol=1.e-6,rtol=0.)
                    data[label][k] = r
        records[src] = dict(model=model,values=data)
        print(src,[(k,round(64*r["p"],5),r["ok"]) for k,r in data["Edge"].items()],flush=True)
        dest.with_name("last.json").write_text(json.dumps(records,allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Predict each selected line measurement from the other 3006 coordinates and four visits. Spent data.")))


if __name__=="__main__":
    run(*sys.argv[1:])
