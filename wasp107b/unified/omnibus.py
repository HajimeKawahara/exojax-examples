"""Joint checks on full, whitened data and the saved line measurements."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import evaluate_amplitude, factorize
from scipy.linalg import block_diag
from scipy.stats import chi2

from coincidence import tests, combine
from detail import conditional, U
from diagnose import profile, joint_check
from errors import selected
from orthogonal import clean
from methods.simultaneous_ranks.ranks import simultaneous


def filters(obs,match,w,pair):
    n = len(obs.data)+2
    v = obs.obs["G395H"]
    assert len(v.data)==len(match.mask)
    a = np.vstack((w,pair["native"]))
    c = np.zeros((len(a)+len(pair["cam"]),n))
    c[:len(a),:len(v.data)] = a@v.L[match.mask]
    camera = ["F322W2","F444W"]
    rows = np.concatenate([obs.rows[k] for k in camera])
    np.testing.assert_array_equal(obs.data[rows],pair["data"])
    c[len(a):,rows] = pair["cam"]@block_diag(*(obs.obs[k].L for k in camera))
    np.testing.assert_allclose(np.linalg.norm(c,axis=1),1.,atol=1.e-7)
    return c


def setup(u,c,parts):
    projected = c-(c@u)@u.T
    sd = np.linalg.norm(projected,axis=1)
    norms = projected[:8]/sd[:8,None]
    inv = np.linalg.inv(norms@norms.T)
    runs = []
    for band,ix in parts.items():
        native = band.startswith("NRS")
        np.testing.assert_array_equal(np.diff(ix),1)
        a,b = ix[0],ix[-1]+1
        v = np.vstack([np.zeros(u.shape[1]),np.cumsum(u[a:b],axis=0)])
        for width in ((1,2,4,8,16,32,64) if native else (1,2,3,4,6,8)):
            weights = (width-np.sum((v[width:]-v[:-width])**2,axis=1))**-.5
            runs.append((0 if native else 1,a,b,width,weights))
    return sd,inv,runs


def measures(e,parts,c,pair,setup):
    sd,inv,runs = setup
    n = 11+len(pair["native"])
    scores = (e@c.T)/sd
    a,b = combine(scores[:,11:n],scores[:,n:],pair["locations"])
    lines = scores[:,:8]
    d = np.sum((lines@inv)*lines,axis=1)
    v = np.c_[np.zeros(len(e)),e.cumsum(axis=1)]
    maxima = np.zeros((len(e),2))
    for j,i,k,m,h in runs:
        y = abs(v[:,i+m:k+1]-v[:,i:k+1-m])*h
        maxima[:,j] = np.maximum(maxima[:,j],y.max(1))
    squares = e*e
    return np.column_stack([squares.sum(1),*(squares[:,ix].sum(1) for ix in parts.values()),
          maxima,d,abs(scores[:,:11]).max(1),a.max(1),b.max(1)])


def evaluate(job,label,obs,c,pair,count,mode):
    source,_,grid = job.partition(":")
    d,f,meta = profile(source,label,obs)
    key,z,u,parts,_ = joint_check.basis(d,f,label)
    np.testing.assert_allclose(z@z,meta["cost"],atol=1.e-6,rtol=0.)
    info = {}
    if mode in ("face","bounded"):
        # Hold the active MIRI fraction fixed, then profile its signed step.
        x = meta["p"][19]
        j = f[key+"_free"]==19
        assert not grid and abs(abs(x)-.05)<1.e-7 and j.sum()==1
        v = -f[key+"_jac"][:-1,j].ravel()
        f[key+"_jac"] = f[key+"_jac"][:,~j]
        f[key+"_free"] = f[key+"_free"][~j]
        full = z-u@(u.T@z)
        _,_,u,parts,_ = joint_check.basis(d,f,label)
        v = v-u@(u.T@v)
        q = v@v
        def step(e):
            h = e@v
            return evaluate_amplitude(h,np.full_like(h,q),lower=-.05-x,upper=.05-x)
        e = z-u@(u.T@z)
        a = step(e)
        np.testing.assert_allclose(e-float(a["a_free"])*v,full,atol=1.e-7)
        info = dict(fraction=x,free_step=float(a["a_free"]),
                    bounded_step=float(a["a_bounded"]),sigma=q**-.5)
    if grid:
        with np.load(U/grid/"forecasts.npz") as g:
            y = g[source+"/"+key]
        z[:-2] = d.residual(y)
        if grid=="uDenseGrid":
            np.testing.assert_allclose(y,f[key+"_y"],atol=1.e-5,rtol=0.)
    if mode=="fixed":
        u = u[:,:0]
    elif mode in ("local","face","bounded"):
        fit = factorize(u,noise_std=np.ones(len(z)))
        test = np.c_[z,c.T]
        np.testing.assert_allclose(fit.apply(test),test-u@(u.T@test),atol=1.e-8)
    else:
        raise ValueError(mode)
    config = setup(u,c,parts)
    seed = 2361981
    rng = np.random.default_rng(seed)
    def table(x):
        e = x-(x@u)@u.T
        if mode=="bounded":
            e -= np.asarray(step(e)["a_bounded"])[:,None]*v
        return measures(e,parts,c,pair,config)
    value = table(z[None,:])
    results = [value]
    for i in range(0,count,512):
        results.append(table(rng.normal(size=(min(512,count-i),len(z)))))
    t = np.vstack(results)
    labels = ["total",*parts,"native","outside","lines","peak","both","sum"]
    out = simultaneous(t,["two"]*7+["upper"]*6)
    expected = chi2.sf(t[0,0],len(z)-u.shape[1])
    p = 2.*min(expected,1.-expected)
    if mode!="bounded":
        assert abs(out.marginal[0]-p)<max(.002,5./np.sqrt(count))
        assert abs(out.marginal[-4]-chi2.sf(t[0,-4],8))<max(.002,5./np.sqrt(count))
    print(job,key,mode,out.global_p,labels[out.marginal.argmin()],
          np.round(out.marginal[-4:],5).tolist(),flush=True)
    return dict(key=key,mode=mode,seed=seed,n=count,rank=u.shape[1],p=out.global_p,
          line_tail=out.marginal[-4] if mode=="bounded" else chi2.sf(t[0,-4],8),**info,
          normal_shift=np.linalg.norm(u.T@z),sd_min=config[0].min(),
          scores=dict(zip(labels,t[0])),marginal=dict(zip(labels,out.marginal)),
          adjusted=dict(zip(labels,out.adjusted)))


def run(count,modes,*items):
    out = Path(os.environ["MCEG_RESULT"])
    match,op = conditional()
    w = clean(match,op)[1][:11]
    record = {}
    for item in items:
        rule,job,tags = item.split("/")
        obs = selected(rule+"-full")
        pair = tests(match,rule,"")
        c = filters(obs,match,w,pair)
        for tag in tags.split(","):
            label = "noise"+rule+"-full"+tag
            for mode in modes.split(","):
                v = evaluate(job,label,obs,c,pair,int(count),mode)
                record[job+"/"+label+"/"+mode] = v
                out.with_name("combined.json").write_text(json.dumps(record))
    out.write_text(json.dumps(dict(summary="Joint ranks on 13 residual statistics. The local projection and specified spectrum are distinct reference experiments on the same five spent transits.")))


if __name__=="__main__":
    run(*sys.argv[1:])
