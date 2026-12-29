"""Sign sensitivity of the eleven existing G395H absorption contrasts."""
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import permutation_test

from detail import conditional, layout, U
from orthogonal import clean


def run(count,refs,*cases):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    names,w,c,_,_ = clean(obs,op)
    assert names[3]=="CH4"
    w = w[:11]
    inv = np.linalg.inv(np.linalg.cholesky(c[:8,:8]))
    ix = layout()[0]["G395H"][obs.mask]
    saved = {}
    for job in refs.split(","):
        saved.update(json.loads((U/job/"tests.json").read_text())["tests"])
    spectra = {}
    for case in cases:
        law,job,tags = case.split("/")
        with np.load(U/job/"fits.npz") as f:
            for tag in tags.split(","):
                k = str(f["noise"+law+"-full"+tag+"_best"])
                spectra[job+"/"+k] = f[k+"_y"][ix]
    y = obs.data[:,None]-np.array(list(spectra.values())).T
    ref = np.array([saved[k]["z"] for k in spectra])
    q = np.array([saved[k]["q"] for k in spectra])
    np.testing.assert_allclose(w@y,ref.T,atol=1.e-8)
    def stat(a):
        return np.stack([np.sum((a[...,:8]@inv.T)**2,axis=-1),
                         np.max(abs(a),axis=-1),abs(a[...,3])],axis=-1)
    expected = stat(ref)
    np.testing.assert_allclose(expected[:,0],q,atol=1.e-8)
    seed = 234782
    def permute(x,n):
        design = x.reshape(len(x),-1)
        def score(signs,axis):
            v = np.moveaxis(signs,axis,-1)@design
            return stat(v.reshape(*v.shape[:-1],*x.shape[1:]))
        return permutation_test((np.ones(len(x)),),score,vectorized=True,
                 permutation_type="samples",alternative="greater",n_resamples=n,
                 batch=256,rng=seed)
    z = np.random.default_rng(seed).normal(size=(6,2,11))
    exact = permute(z,64)
    expected_null = np.array([stat((z*np.array(s)[:,None,None]).sum(0))
                              for s in product((1.,-1.),repeat=len(z))])
    np.testing.assert_allclose(np.sort(exact.null_distribution,axis=0),
                               np.sort(expected_null,axis=0),atol=1.e-10)
    np.testing.assert_allclose(exact.pvalue,(expected_null>=expected_null[0]-1.e-10).mean(0))

    results = {}
    def test(name,x):
        res = permute(x,int(count))
        np.testing.assert_allclose(res.statistic,expected,atol=1.e-7)
        np.testing.assert_allclose(res.pvalue,
            (1+(res.null_distribution>=expected-1.e-9).sum(axis=0))/(1+int(count)),atol=2.e-5)
        signal = x[:,:,3]
        weights = signal**2/(signal**2).sum(0)
        results[name] = dict(groups=len(x),tails=res.pvalue.tolist(),
          methane_sd=np.linalg.norm(signal,axis=0).tolist(),
          inverse_concentration=(1./(weights**2).sum(0)).tolist(),
          largest=weights.max(0).tolist())
        print(name,len(x),np.round(res.pvalue[:2],4).tolist(),flush=True)

    x = obs.white(y)[:,:,None]*(w@obs.L).T[:,None,:]
    for n in (1,8,32,128):
        for shift in sorted({0,n//2}):
            starts = []
            for det in (0,1):
                rows = np.flatnonzero(obs.d==det)
                assert (np.diff(rows)==1).all()
                starts.extend(rows[np.r_[True,np.arange(1,len(rows))%n==shift]])
            test(f"columns-{n}-{shift}",np.add.reduceat(x,starts,axis=0))
    scale = (op.T@obs.cov)@w.T
    np.testing.assert_allclose(scale.T@op.T,w,atol=1.e-9)
    test("conditional",(op.T@y)[:,:,None]*scale[:,None,:])
    data = dict(seed=seed,n=int(count),keys=list(spectra),fields=["joint","max","abs_CH4"],
                observed=expected.tolist(),tests=results)
    out.with_name("signs.json").write_text(json.dumps(data))
    out.write_text(json.dumps(dict(summary="Fixed line tests with paired sign permutations on whitened G395H groups or conditional coordinates. No refit or new observation.")))


if __name__=="__main__":
    run(*sys.argv[1:])
