"""Predict MIRI with atmospheres trained on the other four visits."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from band_forecast import visit
from errors import law
from observations import Observation
from passbands import U, Sample
from solve import contamination
from trial import digest

sys.path.insert(0,str(U/"depot"))
from methods.gaussian_scale_path.scale_path import scale_path

assert digest(U/"depot/methods/gaussian_scale_path/scale_path.py")=="12d6f5716f6318de08eaaa047aa9dff76ac9b4440c638bbb73d1b2da5bceec72"
SCALE = np.array([0.,.5,1.,1.5,2.,3.])


def forecast(y,ix,v,sd,order):
    w = v.wave
    a,b = (w>=6.)&(w<8.),(w>=8.)&(w<=10.)
    masks = [np.ones(len(w),bool),~a,~b,a|b]
    ll = np.empty((4,len(SCALE),len(y)))
    for i,mask in enumerate(masks):
        for j,s in enumerate(SCALE):
            obs = Observation(v.data,v.cov+np.diag((s*sd)**2),w,mask=mask)
            ll[i,j] = visit(y,ix,obs,order=order)[0]-.5*(obs.logdet+mask.sum()*np.log(2.*np.pi))
            if i==0:
                if j==0:
                    mat = v.white(np.column_stack((v.data-y[0,ix],np.diag(sd))))
                    g,d = scale_path(mat.T@mat,1,SCALE)
                # Independent check for a quiet stellar disk.
                ref = -.5*(g[j,0,0]+d[j]+v.logdet+len(w)*np.log(2.*np.pi))
                np.testing.assert_allclose(obs.logp(y[0,ix]),ref,atol=1.e-6,rtol=0.)
    # Subtract each training integral after marginalizing both the stellar
    # fraction and (last column) the discrete Gaussian variance scale.
    full = np.concatenate([ll,logsumexp(ll,axis=1,keepdims=True)-np.log(len(SCALE))],axis=1)
    full[1:] = full[0]-full[1:]
    return full


def run(order):
    archive = json.loads((U/"uCameras384/visits.json").read_text())["MIRI"]
    source = U/"uLeaveMIRI"
    rows = json.loads((source/"scores.json").read_text())
    y,chosen = [],[]
    with np.load(source/"fits.npz") as f:
        for k,v in rows.items():
            assert "MIRI" not in v["chi"] and 19 not in v["free"]
            p = np.array(v["p"])
            y.append(f[k+"_y"]/contamination(p,3400))
            if k==str(f[k[:-4]+"_best"]):
                chosen.append(k)
    assert len(y)==20 and len(chosen)==4
    cases = {}
    for name in ("full","short","Eureka","CASCADe","TEATRO"):
        sample = dict(miri="" if name in ("full","short") else name,subset=["MIRI"],
                      level="none",cut="science" if name=="short" else "full")
        obs = Sample(**sample,covariance=lambda k,w,s:law(k,w,s,"MIRIFloor"))
        v = obs.obs["MIRI"]
        ix = obs.ix["MIRI"][v.mask]
        sd = np.sqrt(Sample(**sample).obs["MIRI"].cov.diagonal())
        tables = {}
        for opt,rule,t in (("relative","Three",sd),("absolute","MIRIFlat",np.full_like(sd,80.))):
            c = Sample(**sample,covariance=lambda k,w,s:law(k,w,s,rule)).obs["MIRI"].cov
            np.testing.assert_allclose(v.cov+np.diag(t*t),c,atol=1.e-7,rtol=0.)
            tables[opt] = forecast(np.stack(y),ix,v,t,order)
        np.testing.assert_allclose(tables["relative"][:,0],tables["absolute"][:,0])
        if name=="full":
            base = [archive["uLeaveMIRI/"+k]["logp"] for k in rows]
            print("reference error",np.max(abs(tables["relative"][0,2]-base)),flush=True)
            if order>=192:
                np.testing.assert_allclose(tables["relative"][0,2],base,atol=1.e-5,rtol=0.)
        cases[name] = {k:q.tolist() for k,q in tables.items()}
        print(name,len(sd),order,flush=True)
    out = Path(os.environ["MCEG_RESULT"])
    data = dict(names=list(rows),chosen=chosen,order=order,blocks=["whole","6-8","8-10","rest"],
                scales=SCALE.tolist()+["average"],logp=cases)
    out.with_name("levels.json").write_text(json.dumps(data,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Forecast MIRI for the four-visit training fits with common or proportional extra SD. Marginalize the untrained stellar term and check both individual and averaged error amplitudes.")))


if __name__=="__main__":
    run(int(sys.argv[1]))
