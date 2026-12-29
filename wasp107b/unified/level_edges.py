"""Forecast the original and shifted rows from exactly the same retained spectrum."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp, log_ndtr

from band_forecast import estimate, summarize, visit
from band_shape import BANDS, SHIFT, Conditional, Observation, training, read, spots, U
from errors import law
from odds_table import supported
from passbands import Sample
from solve import activity
from visit_errors import alternative


def instrument(k,rule,y,n,logw,ref,old):
    f,_ = spots(n)
    s = Sample(level="none",subset=[k],cut="full",covariance=lambda key,w,e:
               alternative(key,w,e,rule) if rule!="Three" else law(key,w,e,rule))
    v,ix = s.obs[k],s.ix[k]
    spans = [((lo<=v.wave)&(v.wave<=hi)) for lo,hi in (BANDS[k],SHIFT[k])]
    cut = spans[0]|spans[1]
    q = 2 if k=="F444W" else 1
    assert cut.sum()==(22 if q==2 else 4)
    obs = Observation(v.data,v.cov,v.wave,mask=~cut)
    def nodes(z):
        return visit(y,ix,z,order=n,nodes=True)[0]-.5*(z.logdet+len(z.data)*np.log(2.*np.pi))
    terms = nodes(obs)
    outside,whole = [logsumexp(t,axis=1) for t in (terms,nodes(v))]
    start = ref["labels"].index("full/drop"+k)
    for tag,d in (("outside",outside),("whole",whole)):
        actual = ref["log_z"][start]+logsumexp(logw[:,start]+d)
        np.testing.assert_allclose(actual,old[k+"/"+rule+"/"+tag][0],atol=1.e-5,rtol=0.)
    op = Conditional(v.cov,np.eye(len(cut))[~cut],cut)
    assert op.rank==cut.sum()
    c = activity(3400)[1][ix]
    color = (1.-np.minimum(f,0.)[:,None]*c)/(1.+np.maximum(f,0.)[:,None]*c)
    select = np.array([spans[0]&~spans[1],spans[0]&spans[1],spans[1]&~spans[0]])[:,cut]
    assert select[0].sum()==select[2].sum()==q
    a = select/select.sum(1,keepdims=True)
    a = np.vstack([a,a[2]-a[0]])
    x = np.vstack([np.eye(cut.sum()),a])
    noise = np.diag(x@op.cov@x.T)
    weighted = terms-outside[:,None]
    tail,means,second = [],[],[]
    for i in range(0,len(y),32):
        mu = y[i:i+32,ix][:,None,:]*color
        d = v.data-mu
        residual = d[:,:,cut]-d[:,:,~cut]@op.gain.T
        np.testing.assert_allclose(residual[-1,-1],v.data[cut]-op.mean(mu[-1,-1],obs.data),atol=1.e-7)
        r = residual@x.T
        w = weighted[i:i+len(mu),:,None]
        means.append(np.sum(np.exp(w)*r,axis=1))
        second.append(np.sum(np.exp(w)*r**2,axis=1))
        z = r[:,:,-4:]/np.sqrt(noise[-4:])
        tail.append(logsumexp(w+log_ndtr(np.concatenate([z,-z],axis=2)),axis=1))
    return dict(outside=outside,whole=whole,tail=np.vstack(tail),mean=np.vstack(means),
                second=np.vstack(second),noise=noise,wave=v.wave[cut],data=x@v.data[cut])


def evaluate(src,n):
    name = "uErrOmit" if "Bare" in src else "uErrCS"
    old = read(name,"integrals")[src]["values"]
    ref = read(src,"reference")
    with np.load(U/src/"draws.npz") as f:
        y,pi = f["y"],f["pi"][f["take"]]
        lw = training(src,n,ref,f["lw"])
    camera = instrument("F444W","Three",y,n,lw,ref,old)
    result = {}
    for rule in ("Three","MIRIHalf"):
        m = instrument("MIRI",rule,y,n,lw,ref,old)
        if rule=="Three":
            joint = lw[:,ref["labels"].index("full/joint")]-camera["whole"]-m["whole"]
        both = joint+camera["outside"]+m["outside"]
        for k,r in (("F444W",camera),("MIRI",m)):
            cols = np.column_stack([np.zeros(len(y)),r["tail"]])
            mass,cov = estimate((both+np.log(pi))[:,None]+cols,pi)
            t = summarize(mass)
            table = np.column_stack([t.log_z,t.ess,t.peak,np.sqrt(cov.diagonal())])
            prob = np.exp(t.log_z[1:]-t.log_z[0]).reshape(2,4)
            np.testing.assert_allclose(prob.sum(0),1.,atol=1.e-8,rtol=0.)
            w = np.exp(t.log_weights[:,0])
            error = w@r["mean"]
            spread = np.sqrt(w@r["second"]-error**2+r["noise"])
            ok = [supported(a) for a in table]
            flags = [ok[0] and ok[i] and ok[i+4] for i in range(1,5)]
            result[rule+"/"+k] = dict(wave=r["wave"],data=r["data"],table=table,
                error=error,sd=spread,cdf=prob[0],training=ok[0],supported=flags)
    return result


def run(*sources):
    out = Path(os.environ["MCEG_RESULT"])
    data = {}
    for src in sources:
        low,high = [evaluate(src,n) for n in (96,192)]
        for key,r in high.items():
            q = low[key]
            assert r["training"]==q["training"] and r["supported"]==q["supported"]
            gaps = [abs(r["table"][:,0]-q["table"][:,0]).max()]
            gaps.extend(abs(r[t]-q[t]).max() for t in ("cdf","error","sd"))
            assert max(gaps[:2])<1.e-5 and max(gaps[2:])<1.e-4
            r["gap"] = gaps
            print(src,key,r["supported"],r["table"][0,1],r["error"][-4:],flush=True)
        data[src] = high
        out.with_name("edges.json").write_text(json.dumps(data,allow_nan=False,default=lambda x:x.tolist()))
    out.write_text(json.dumps(dict(summary="Simultaneous forecasts of all 26 withheld rows. Check support before interpreting edge contrasts. These positions were selected.")))


if __name__=="__main__":
    run(*sys.argv[1:])
