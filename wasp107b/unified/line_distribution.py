"""Posterior predictions for eight correlated line measurements conditional on the means."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp, entr

from native import conditional, stellar, update, U
from orthogonal import clean


def distribution(source,inputs,law,obs,op,w):
    a = dict(np.load(U/source/"draws.npz"))
    b = dict(np.load(U/inputs/"draws.npz"))
    np.testing.assert_array_equal(a["take"],b["take"])
    change = dict(Mix=b["shift"],Transfer=b["transfer"],Edge=0.)[law]
    p = a["p"]
    values = np.column_stack((b["ratio"],p[:,6]>=-6.,p[:,5]-p[:,4]))
    logp,pred = stellar(a["y"],obs,op,w[:8])
    ll = logp[:,:,1]
    base = a["lw"][:,1]+change
    base -= logsumexp(base)
    joint = (base[:,None]+ll-logsumexp(ll,axis=1,keepdims=True)).ravel()
    np.testing.assert_allclose(logsumexp(joint),0.,atol=1.e-8)
    index = np.repeat(np.arange(len(base)),ll.shape[1])
    return joint,pred.reshape(-1,8),index,base,values,change


def simulate(seed,k,means,probability,cov):
    rng = np.random.default_rng(int(seed))
    simulated = means[rng.choice(len(means),size=k,p=probability)]
    simulated += rng.multivariate_normal(np.zeros(8),cov,size=k)
    return simulated


def run(source,inputs,law,n,seed,*peers):
    start = time.monotonic()
    n = int(n)
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    names,w,c,_,_ = clean(obs,op)
    y = w@obs.data
    cov = c[:8,:8]
    # All eleven diagnostic measurements live in the first eight directions.
    basis = np.linalg.solve(cov,c[:8,:11])
    np.testing.assert_allclose(basis.T@w[:8],w[:11],atol=1.e-10)
    np.testing.assert_allclose(basis.T@cov@basis,c[:11,:11],atol=1.e-8)
    joint,means,index,base,values,change = distribution(source,inputs,law,obs,op,w)
    probability = np.exp(joint)
    mu = probability@means
    scale = np.sqrt(1.+probability@(((means-mu)@basis)**2))
    k = max(100000,n)
    simulated = simulate(seed,k,means,probability,cov)
    score = (y[:8]-mu)@basis/scale
    draws = (simulated-mu)@basis/scale
    peak = np.max(abs(draws),axis=1)
    # Keep a bound on any omitted mass for the simulation updates.
    keep = joint>np.log(1.e-15)
    omitted = probability[~keep].sum()
    assert omitted<1.e-9
    subset = joint[keep],means[keep],index[keep]
    height = -.5*np.linalg.slogdet(cov)[1]-4*np.log(2.*np.pi)
    print(source,law,"retained",keep.sum(),"of",len(keep),"omitted",omitted,flush=True)

    def evaluate(point,whole=False):
        weights,model,ids = (joint,means,index) if whole else subset
        q = update(weights,point,model,cov)
        limit = 0. if whole else omitted*np.exp(height-q.log_change)/(1.-omitted)
        if limit>1.e-6:
            return evaluate(point,True)
        post = np.bincount(ids,weights=np.exp(q.log_weights),minlength=len(base))
        kl = -entr(post).sum()-post@base
        assert kl>=-1.e-8
        return np.r_[q.log_change,kl,post@values,1./(post@post),post.max(),limit],post

    actual,prob = evaluate(y[:8],True)
    old = np.load(U/(source[:-3]+"Clean")/"weights.npz")["add_lines"]+change
    np.testing.assert_allclose(prob,np.exp(old-logsumexp(old)),atol=1.e-9)
    ref = json.loads((U/inputs/"elements.json").read_text())["1.0"][law+"-"+source]
    np.testing.assert_allclose(actual[2:4],[ref["add_lines"][t] for t in ("ratio","above")])
    if peers:
        scores = {}
        for spec in peers:
            job,other,atoms = spec.split("/")
            record = json.loads((U/job/"lines.json").read_text())
            assert (other,law,n)==(record["source"],record["law"],record["repeats"])
            logits,pred = distribution(other,atoms,law,obs,op,w)[:2]
            points = simulate(record["seed"],record["maxima"],pred,np.exp(logits),cov)[:n]
            original = np.load(U/job/"replicates.npz")["summaries"]
            for i in np.linspace(0,n-1,9,dtype=int):
                logp = update(logits,points[i],pred,cov).log_change
                np.testing.assert_allclose(logp,original[i,0],atol=1.1e-6,rtol=0.)
            if other==source:
                np.testing.assert_array_equal(points,simulated[:n])
                np.testing.assert_allclose(actual,record["measured"],atol=1.e-9)
                scores[job] = original[:,[0,5,6,7]]
            else:
                sample = np.empty((n,4))
                for i,point in enumerate(points):
                    sample[i] = evaluate(point)[0][[0,5,6,7]]
                    if (i+1)%2000==0:
                        print(job,i+1,round(time.monotonic()-start,1),flush=True)
                assert np.isfinite(sample).all() and sample[:,3].max()<=1.e-6
                scores[job] = sample
        np.savez_compressed(out.with_name("cross.npz"),measured=actual[0],**scores)
        out.write_text(json.dumps(dict(summary="Same line predictions evaluated on both sets of simulations. Compare only within a shared set.")))
        return
    sample = np.empty((n,len(actual)))
    total = np.zeros_like(base)
    for i,point in enumerate(simulated[:n]):
        sample[i],post = evaluate(point)
        total += post
        if (i+1)%500==0:
            print(i+1,round(time.monotonic()-start,2),flush=True)
    target = np.exp(base)@values
    se = np.std(sample,axis=0)/np.sqrt(n)
    diff = sample[:,2:5].mean(0)-target
    error = np.divide(diff,se[2:5],out=np.zeros_like(diff),where=se[2:5]>0.)
    assert np.all(abs(diff)<=6.*se[2:5]+1.e-12)
    d = dict(source=source,law=law,seed=int(seed),repeats=n,maxima=k,
             scores=dict(zip(names[:11],score)),max_tail=np.mean(peak>=np.max(abs(score))),
             measured=actual.tolist(),mean=sample.mean(0).tolist(),mean_error=se.tolist(),
             quantiles=np.quantile(sample,[.025,.16,.5,.84,.975],axis=0).tolist(),
             cdf=np.mean(sample<=actual,axis=0).tolist(),base=target.tolist(),
             recovery=error.tolist(),tv=.5*abs(total/n-np.exp(base)).sum(),
             weak=np.mean((sample[:,5]<100)|(sample[:,6]>=.10)),
             max_bound=sample[:,7].max(),discarded=omitted,
             labels="log_score entropy C_over_O CH4_above_1 log_CO_over_CO2 ESS peak bound")
    assert np.isfinite(sample).all() and max(abs(error))<6.
    np.savez_compressed(out.with_name("replicates.npz"),summaries=sample)
    out.with_name("lines.json").write_text(json.dumps(d))
    out.write_text(json.dumps(dict(summary="Measured and simulated posterior changes under "+law+
        " for eight preselected directions on used data. Check atmospheric support and replication.")))


if __name__=="__main__":
    run(*sys.argv[1:])
