"""Stress-test the conditional G395H line forecast against local column defects."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize
from scipy.special import logsumexp, ndtr

from native import conditional, stellar, U
from orthogonal import clean


def filters():
    obs,op = conditional()
    names,w,_,_,_ = clean(obs,op)
    t = op.T
    x = t@(obs.cov@w.T)
    np.testing.assert_allclose(x.T@t,w,atol=1.e-10)
    wavelength = obs.wave
    regions = {"full":(0.,0.)}
    for lo in np.arange(2.87,wavelength.max(),.04):
        if np.any((wavelength>=lo)&(wavelength<lo+.04)):
            regions[f"{lo:.2f}"] = (lo-.006,lo+.046)
    regions.update(core=(3.28,3.36),blue=(3.05,3.28),lists=(3.13,3.4426),red=(4.5,5.))
    idx = [0,2,3,9]
    gases = [names[i] for i in idx]
    assert gases==["H2O","CO","CH4","CH4Only"]
    weights,retained,deleted = [],[],[]
    for key,(lo,hi) in regions.items():
        drop = (wavelength>=lo)&(wavelength<=hi)
        bad = t[:,drop]
        s = np.linalg.norm(bad,axis=0)
        use = s>1.e-12
        nuisance = np.column_stack((x[:,11:],bad[:,use]/s[use]))
        other = np.delete(x[:,:8],3,axis=1)
        def residual(d,z):
            f = factorize(d,noise_std=np.ones(op.rank))
            return np.asarray(f.adjoint(f.apply(z)))
        h = np.column_stack((residual(nuisance,x[:,idx[:3]]),
                             residual(np.column_stack((nuisance,other)),x[:,9])))
        power = (h*h).sum(0)
        np.testing.assert_allclose(power,(h*x[:,idx]).sum(0),atol=1.e-8)
        assert power.min()>1.e-10
        z = (h/np.sqrt(power)).T@t
        np.testing.assert_allclose(z[:,drop],0.,atol=1.e-9)
        np.testing.assert_allclose(np.diag(z@obs.cov@z.T),1.,atol=1.e-8)
        if key=="full":
            np.testing.assert_allclose(z,w[idx],atol=1.e-9)
        weights.append(z)
        retained.append(power)
        deleted.append(int(drop.sum()))
        print(key,deleted[-1],np.round(power,3),flush=True)
    matrix = np.vstack(weights)
    np.testing.assert_allclose(matrix@obs.cov@op.bins.T,0.,atol=1.e-6)
    return dict(w=matrix,gases=gases,regions=list(regions),limits=list(regions.values()),
                power=retained,deleted=deleted)


def forecast(source,inputs,file):
    obs,op = conditional()
    f = np.load(U/file/"filters.npz")
    a = dict(np.load(U/source/"draws.npz"))
    b = dict(np.load(U/inputs/"draws.npz"))
    np.testing.assert_array_equal(a["take"],b["take"])
    v = f["w"]
    y = v@obs.data
    logp,pred = stellar(a["y"],obs,op,v)
    ll = logp[:,:,1]
    diff = y-pred.reshape(-1,len(y))
    del pred
    cond = ll-logsumexp(ll,axis=1,keepdims=True)
    record = dict(source=source,filters=file,results={})
    ref = json.loads((U/(source[:-3]+"Clean")/"contrast.json").read_text())["forecasts"]
    for law,d in dict(Mix=b["shift"],Transfer=b["transfer"],Edge=0.).items():
        u = a["lw"][:,1]+d
        mass = np.exp(cond+u[:,None]-logsumexp(u)).ravel()
        np.testing.assert_allclose(mass.sum(),1.)
        avg = mass@diff
        scale = np.sqrt(1.+mass@((diff-avg)**2))
        cdf = mass@ndtr(diff)
        data = {}
        for i,gas in enumerate(f["gases"]):
            g = slice(i,None,len(f["gases"]))
            if law=="Edge":
                np.testing.assert_allclose([avg[i],scale[i],cdf[i]],
                        [ref[gas][k] for k in ("residual","sd","cdf")],atol=1.e-7)
            data[gas] = dict(score=(avg[g]/scale[g]).tolist(),cdf=cdf[g].tolist())
        record["results"][law] = data
        print(source,law,np.round(np.array(data["CH4"]["score"])[[0,-4,-3,-2,-1]],3),flush=True)
    return record


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    if len(sys.argv)==1:
        np.savez(out.with_name("filters.npz"),**filters())
    else:
        out.with_name("local.json").write_text(json.dumps(forecast(*sys.argv[1:])))
    out.write_text(json.dumps(dict(summary="Conditional line forecasts retaining all means and suppressing selected columns in the contrasts only.")))
