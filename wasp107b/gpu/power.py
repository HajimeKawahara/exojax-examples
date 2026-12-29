"""Exact Gaussian tails and an independent simulation of the frozen rejection regions."""
import numpy as np
from scipy.special import ndtr

from criteria import rate, LEVEL, NTEST
from falsify import assess


def interval_sample(cov, size, rng):
    d,u = np.linalg.eigh(cov)
    assert d.min() >= -1.e-9*d.max()
    keep = d>1.e-14*d.max()
    return rng.normal(size=(size,keep.sum()))@(np.sqrt(d[keep])[:,None]*u[:,keep].T)


def simulate(x,seed,n=NTEST):
    rng = np.random.default_rng(seed)
    # The rejection test and both shifted controls are linear projections.
    # Draw their joint law so the baseline and optimized tests use paired errors.
    m,e,s = x["projected"],x["translations"],x["sd"]
    A = x["axes"]
    low,limit = x["lo"],x["limit"]
    def valid(t):
        return ((t[:,3:]>=x["lo"][3:])&(t[:,3:]<=x["hi"][3:])).all(1)
    lower = ndtr((low[None,:2]-m[:,0,:2]-e[:,:,:2].min(1))/s[:,:2])
    upper = ndtr((m[:,1:,:3]+e[:,:,:3].max(1)[:,None,:]-limit[:3])/s[:,:3][:,None,:])
    nominal = ndtr((low[None,None,:2]-m[:,:,:2])/s[:,:2][:,None,:])
    worst = ndtr((low[None,None,:2]-m[:,:,:2]-e[:,:,:2].max(1)[:,None,:])/s[:,:2][:,None,:])
    upper[:,-2:] = ndtr((m[:,-2:,:3]+x["off_e"][:,:,:,:3].max(2)-limit[:3])/x["off_sd"][:,:,:3])
    bound = dict(reject=lower.max(0).tolist(),line=upper[:,-2:,2].max(),support=upper[:,:,0].max())
    assert max(*bound["reject"],bound["line"],bound["support"])<LEVEL
    check = {}
    for axis,label in enumerate(("reject","halves")):
        j = lower[:,axis].argmax()
        location = m[j,0,axis]+e[j,:,axis].min()
        check[label] = rate(rng.normal(location,s[j,axis],1000000)<low[axis])
    for axis,label,first in ((0,"support",0),(2,"line",len(x["names"])-3)):
        values = upper[:,first:,axis]
        j,r = np.unravel_index(np.argmax(values),values.shape)
        k = first+r+1
        if k>=len(x["names"])-2:
            location = m[j,k,axis]+x["off_e"][j,k-len(x["names"]),:,axis].max()
            sd = x["off_sd"][j,k-len(x["names"]),axis]
        else:
            location = m[j,k,axis]+e[j,:,axis].max()
            sd = s[j,axis]
        check[label] = rate(rng.normal(location,sd,1000000)>limit[axis])
    worst_cases = [np.unravel_index(np.argmin(worst[:,1:5,i]),worst[:,1:5,i].shape) for i in range(2)]
    table,challenge = {},{}
    for j,v in enumerate(x["variants"]):
        noise = interval_sample(A@x["cov"][j]@A.T,n,rng)
        records = {}
        for k,name in enumerate(x["names"]):
            error = noise
            if k>=len(x["names"])-2:
                off = A@x["modes"][j,k-len(x["names"])]
                error = interval_sample(A@x["raw"][j]@A.T+off@off.T,n,rng)
            t = error+m[j,k]
            ctl = valid(t)
            a,b = (t[:,:2]<low[:2]).T&ctl
            records[name] = dict(reject=rate(a),halves=rate(b),veto=rate(~ctl),
                paired_gain=float(a.mean()-b.mean()),
                paired_se=float(np.std(a.astype(float)-b)/np.sqrt(n)),
                before_veto=nominal[j,k].tolist(),worst_before_veto=worst[j,k].tolist())
        table[v] = records
        for i,(jj,kk) in enumerate(worst_cases):
            if jj==j:
                k = kk+1
                h = e[j,:,i].argmax()
                t = noise+m[j,k]+e[j,h]
                a,b = (t[:,:2]<low[:2]).T&valid(t)
                challenge[("optimized","halves")[i]] = dict(
                    rival=x["names"][k],noise=v,shift=x["shift_names"][h],
                    reject=rate(a),halves=rate(b),veto=rate(~valid(t)))
    # Verify the actual implementation on a synthetic vector. The remaining
    # Monte Carlo draws use the smaller sufficient projection for the line veto.
    z = rng.multivariate_normal(x["loc"][0,0],x["cov"][0],method="cholesky")
    report = assess(x,z)
    np.testing.assert_allclose(report["stats"],A@z)
    proj = np.vstack([A,x["lr"][:,-2:].reshape(-1,len(z))])
    injection = {}
    for j,v in enumerate(x["variants"]):
        noise = interval_sample(proj@x["raw"][j]@proj.T,n,rng)
        parameters = rng.normal(size=(n,x["modes"].shape[-1]))
        for k in (-2,-1):
            base = x["loc"][j,k]
            direction = x["loc"][j,0]-base
            eight = 8*s[j,2]/(A[2]@direction)
            assert eight>0.
            result = {}
            for scale in (0.,.5,1.,2.,eight):
                # Eight-sigma electronics check uses a deterministic perturbation.
                # Physical injections include uncertainty in both the unperturbed
                # spectrum and the gas contribution at the indicated fraction.
                h = 0. if scale==eight else scale
                modes = h*x["modes"][j,0]+(1.-h)*x["modes"][j,k]
                y = noise+parameters@(proj@modes).T+proj@(base+scale*direction)
                lr = y[:,5:].reshape(n,len(x["variants"]),2)-x["bias"][None,:,-2:]
                ctl = valid(y[:,:5])
                success = ctl&(y[:,2]>limit[2])&(lr.min((1,2))>0.)
                result["positive8" if scale==eight else str(scale)] = dict(scale=scale,**rate(success))
            injection[v+"_"+x["names"][k]] = result
    checks = dict(
        exact_size=bool(max(*bound["reject"],bound["line"],bound["support"])<=LEVEL),
        simulated_size=bool(max(c["hi"] for c in check.values())<=LEVEL),
        zero=bool(max(r["0.0"]["hi"] for r in injection.values())<=LEVEL),
        positive=bool(min(r["positive8"]["lo"] for r in injection.values())>=.95))
    return dict(seed=seed,n=n,exact_size_bound=bound,size_check=check,checks=checks,
                power=table,adversarial=challenge,injection=injection)
