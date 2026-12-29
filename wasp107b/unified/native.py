"""Add and remove selected native measurements with stellar coverage integrated jointly."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp, ndtr

from detail import conditional
from marginal import LABELS, spots
from passbands import layout, U
from solve import activity
from trial import digest

assert digest(U/"depot/methods/contrast_update/contrasts.py")=="0e1953fac8ef54fa3be8f4747a6728ccc44b3059a8a83932caf3bf8c57219c64"
from methods.contrast_update.contrasts import directions, update


def filters(obs,op,extended=False):
    raw = np.load(U/"uSOshape/spectra.npz")
    names = list(raw["names"])+["fitCO","fitCH4","fitCS2","fitT"]
    ix = layout()[0]["G395H"][obs.mask]
    def best(job,tag):
        with np.load(U/job/"fits.npz") as a:
            return a[str(a["pMeans"+tag+"_best"])+"_y"][ix]
    tag = "CS2+loss285"
    base = best("uProfile",tag)
    np.testing.assert_allclose(base,raw["predictions"][ix,0],rtol=0.,atol=1.e-5)
    dif = [base-best("uAblate",tag+"+no"+k) for k in ("CO","CH4")]
    dif.append(base-best("uProfile","plain+loss285"))
    with np.load(U/"uProfile/fits.npz") as a:
        d = "pMeans"+tag
        dif.append(a[d+"_545_y"][ix]-a[d+"_480_y"][ix])
    W = directions(op.T,np.vstack([raw["signals"][obs.mask].T,dif]))
    if extended:
        from orthramp import factorize
        t,w = op.T,obs.wave
        x = np.c_[np.ones(len(w)),w,w>3.77,(w>3.77)*w]
        fit = factorize(t@x,noise_std=np.ones(op.rank))
        for gas,job,source in (("CH4","uAgainCH","uObservedCH"),("CS2","uLongCS","uObservedCS")):
            h = np.load(U/job/"weights.npz")["all_native"]
            z = t.T@np.asarray(fit.adjoint(fit.apply(t@obs.cov@h)))
            ref = json.loads((U/source/"directions.json").read_text())["tests"]["clean"]
            z /= ref["sd"]
            np.testing.assert_allclose(z@obs.data,ref["observed"],atol=1.e-6,rtol=0.)
            W = np.vstack((W,z))
            names.append("design"+gas)
    cov = W@obs.cov@W.T
    np.testing.assert_allclose(np.diag(cov),1.,atol=1.e-8)
    np.testing.assert_allclose(W@obs.cov@op.bins.T,0.,atol=1.e-7)
    return names,W,(cov+cov.T)/2


def stellar(y,obs,op,W,order=96):
    f,lw = spots(order)
    ix = layout()[0]["G395H"][obs.mask]
    c = activity(3400)[1][ix,None]
    colors = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
    left,s,right = np.linalg.svd(colors,full_matrices=False)
    left,right = left[:,:8],s[:8,None]*right[:8]
    np.testing.assert_allclose(left@right,colors,atol=1.e-12,rtol=0.)
    base,extra = op.bin_operator,op.T
    anchor = base@obs.data,extra@obs.data
    post,fore = [],[]
    for i in range(0,len(y),48):
        z = y[i:i+48,ix,None]*left
        def project(a):
            return (a@z)@right
        def ll(a,b):
            v = b[None,:,None]-project(a)
            return -.5*np.einsum("ijk,ijk->ik",v,v)
        m = ll(base,anchor[0])+lw
        post.append(np.stack([m+ll(extra,anchor[1]),m],axis=2))
        fore.append(project(W).transpose(0,2,1))
    return np.concatenate(post),np.concatenate(fore)


def archived():
    from storage import archive
    pred = json.loads((U/"uStorage/storage.json").read_text())["comparison"]
    cases = {k:(p,y) for k,p,y in archive()}
    assert set(cases)==set(pred)
    p,y = map(np.stack,zip(*cases.values()))
    ll = np.stack([pred[k]["ll"] for k in cases])
    return dict(p=p,y=y,ll=ll,lw=ll-logsumexp(ll,axis=0))


def run(source="check",mode="original",save=""):
    out = Path(os.environ["MCEG_RESULT"])
    start = time.monotonic()
    a = archived() if source=="check" else dict(np.load(U/source/"draws.npz"))
    obs,op = conditional()
    assert mode in ('original','design','orthogonal')
    if mode=='orthogonal':
        from orthogonal import clean
        names,W,cov,groups,retained = clean(obs,op)
    else:
        names,W,cov = filters(obs,op,mode=='design')
    logp,pred = stellar(a["y"],obs,op,W)
    value = W@obs.data
    marg = logsumexp(logp,axis=1)
    diff = marg[:,0]-marg[:,1]
    for k in (0,3,6):
        np.testing.assert_allclose(diff,a["ll"][:,k]-a["ll"][:,k+1],atol=1.e-6,rtol=0.)
    print("Checked",len(pred),"spectra in",round(time.monotonic()-start,1),flush=True)
    # Stars are conditional on this draw and the sampling of G395H alone.
    # The other visits are already integrated in the atmospheric weights.
    lw = a["lw"][:,:2]
    full = logp-marg[:,None,:]+lw[:,None,:]
    avg = np.exp(full[:,:,1].ravel())
    pred = pred.reshape(-1,len(names))
    record = {}
    for i,key in enumerate(names):
        residual = value[i]-pred[:,i]
        cdf = avg@ndtr(residual)
        tail = min(1.,2.*min(cdf,1.-cdf))
        offset = avg@residual
        record[key] = dict(residual=offset,sd=np.sqrt(1.+avg@(residual-offset)**2),
                           cdf=cdf,p=tail,bound=min(1.,tail*(len(names) if mode=='orthogonal' else (12 if i<12 else 2))))
    sets = {k:[i] for i,k in enumerate(names)}
    sets.update(dual=[8,9],gases=[8,9,10],refit=list(range(8,12)),
                lines=list(range(8)),union=list(range(12)))
    if mode=='design':
        sets.update(design=[12,13])
    if mode=='orthogonal':
        sets = groups
    tests,weights = {},{}
    for key,keep in sets.items():
        ix = np.array(keep)
        args = value[ix],pred[:,ix],cov[np.ix_(ix,ix)]
        tests[key] = {}
        for j,label in enumerate(("remove","add")):
            q = update(full[:,:,j].ravel(),*args,**(dict(keep=[],from_full=True) if j==0 else {}))
            new = logsumexp(q.log_weights.reshape(full.shape[:2]),axis=1)
            w = np.exp(new)
            if save:
                weights[label+"_"+key] = new
            ref = np.exp(lw[:,0])
            tests[key][label] = dict(log_change=q.log_change,ess=1./(w@w),peak=w.max(),
                            temperature=w@a["p"][:,1],kl=ref@(lw[:,0]-new))
    result = dict(source=source,labels=LABELS[:2],names=names,cov=cov.tolist(),value=value.tolist(),
                  posterior_temperatures=(np.exp(lw).T@a["p"][:,1]).tolist(),forecasts=record,tests=tests,
                  max_error=float(np.max(abs(diff-(a["ll"][:,0]-a["ll"][:,1])))))
    if mode=='orthogonal':
        result["retained"] = retained
    if save:
        assert save=="carbon" and mode in ("design","orthogonal") and source!="check"
        np.savez(out.with_name("weights.npz"),source=source,take=a["take"],**weights)
    out.with_name("contrast.json").write_text(json.dumps(result))
    out.write_text(json.dumps(dict(summary="Conditional information on matched columns from "+source+
        ". Stellar fractions shared between mean and contrast. Check weight diagnostics and seed differences.")))


if __name__=="__main__":
    run(*sys.argv[1:])
