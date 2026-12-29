"""One signed profile test per molecule. The line gate is nested in support."""
import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri
from scipy.stats import chi2

from criteria import ALPHA, LEVEL

K = -ndtri(ALPHA)
KCTL = -ndtri(.0005)


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def directed(x, axes):
    """Predictive ranges for axes in fixed conditional coordinates."""
    m = x["loc"]@axes.T
    e = x["shifts"]@axes.T
    sigma = np.sqrt(((axes@x["cov"])*axes).sum(-1))
    return m,e,sigma


def robust(x,start):
    """Refine an axis against every discrete shift and noise choice in a signal subspace."""
    d = x["loc"][0,0]-x["loc"][0,1:5]
    u,sv,_ = np.linalg.svd(np.column_stack([start,d.T,x["shifts"][0].T]),full_matrices=False)
    basis = u[:,sv>1.e-7*sv[0]]
    m,e = x["loc"][:,:5]@basis,x["shifts"]@basis
    v = (basis.T@x["cov"])@basis
    a = m[:,0,None]+e
    b = (m[:,1:,None]+e[:,None]).reshape(len(m),-1,len(v[0]))

    def constraints(z,gradient=False):
        w,t,q = z[:-2],z[-2],z[-1]
        h = v@w
        s = np.sqrt(np.maximum(1.e-20,h@w))
        if not gradient:
            return np.r_[(a@w-K*s[:,None]-t).ravel(),(t-q*s[:,None]-b@w).ravel(),d@basis@w]
        def rows(y,dt,dq):
            return np.column_stack([y.reshape(-1,len(w)),np.full(y.shape[:2],dt).ravel(),
                                    np.broadcast_to(dq,y.shape[:2]).ravel()])
        g = h[:,None,:]/s[:,None,None]
        return np.vstack([rows(a-K*g,-1,0.),rows(-b-q*g,1,-s[:,None]),rows((d@basis)[None],0.,0.)])

    w = unit(basis.T@start)
    s = np.sqrt((v@w)@w)
    t = (a@w-K*s[:,None]).min()
    q = ((t-b@w)/s[:,None]).min()
    initial = np.r_[w,t,q]
    resp = minimize(lambda z:-z[-1],initial,jac=lambda z:np.r_[np.zeros(len(z)-1),-1.],
        method="SLSQP",constraints=[dict(type="eq",fun=lambda z:z[:-2]@z[:-2]-1.),
        dict(type="ineq",fun=constraints,jac=lambda z:constraints(z,True))],
        options=dict(ftol=5.e-9,maxiter=120))
    return unit(basis@resp.x[:-2]) if resp.success else start


def candidates(x):
    """Optimize worst directional rejection power on the means, before validation."""
    # First four rivals address composition and geometry, the remainder control the gas.
    diff = x["loc"][0,0]-x["loc"][0,1:5]
    line = x["loc"][0,0]-x["loc"][0,-2]
    cov = x["cov"][0]
    directions = {"halves":x["baseline"],"line":line}
    for factor in (0.,1.,10.,100.):
        delta = x["shifts"][0]
        mat = cov+factor*(delta.T@delta)/len(delta)
        chol = cholesky(mat,lower=True)
        shape = cho_solve((chol,True),diff.T).T
        gram = shape@diff.T
        initial = np.full(len(diff),1./len(diff))
        sol = minimize(lambda a:a@gram@a,initial,jac=lambda a:2*gram@a,
                       method="SLSQP",bounds=[(0.,1.)]*len(diff),
                       constraints={"type":"eq","fun":lambda a:a.sum()-1},options={"ftol":1.e-13})
        assert sol.success
        prefix = "shrink"+str(factor)
        directions[prefix] = sol.x@shape
        for name,row in zip(x["names"][1:5],shape):
            directions[prefix+"_"+name] = row
        for base,vec in enumerate((sol.x@shape,shape[0])):
            for i,phi in enumerate(np.arange(1,24)*np.pi/24):
                directions[prefix+"_mix"+str(base)+"_"+str(i)] = unit(vec)*np.cos(phi)+unit(line)*np.sin(phi)
    names = list(directions)
    A = unit(np.array(list(directions.values())))
    A = np.vstack([A,-A])
    labels = names+["reverse_"+s for s in names]
    m,e,s = directed(x,A)
    lower = np.min(m[:,0]+e.min(1)-K*s,axis=0)
    z = (lower-m[:,1:5].max(1)-e.max(1))/s
    power = ndtr(z.min(0))
    valid = np.min(diff@A.T,axis=0)>0.
    assert np.any(valid)
    best = np.argmax(np.where(valid,power,-1.))
    simple = max((0,len(names)),key=lambda i:power[i])
    report = {labels[i]:float(p) for i,p in enumerate(power)}
    new = robust(x,A[best])
    m,e,s = directed(x,new[None])
    lo = np.min(m[:,0]+e.min(1)-K*s)
    p = float(ndtr(np.min((lo-m[:,1:5].max(1)-e.max(1))/s)))
    report["refined"] = p
    if p>power[best] and np.min(diff@new)>0.:
        return new,A[simple],"refined",report
    return A[best],A[simple],labels[best],report


def design(x):
    from forecast import time_check
    main,base,name,search = candidates(x)
    loc = x["loc"]
    d = loc[0,0]-loc[0,1:]
    j = x["modes"][0,1]
    line = unit(cho_solve((cholesky(x["raw"][0]+j@j.T,lower=True),True),d[-2]))
    basis = np.linalg.qr(np.column_stack([d.T,main,line,base]))[0]
    shifted = unit((x["offsets"]-basis@(basis.T@x["offsets"])).T)
    axes = np.vstack([main,base,line,shifted])
    temporal = time_check(x,axes)
    loc = x["loc"]
    m,e,s = directed(x,axes)
    oe = x["off"]@axes.T
    os = np.sqrt(((axes@x["raw"])*axes).sum(-1)[:,None]+((axes@x["modes"][:,1:])**2).sum(-1))
    low = m[:,0]+e.min(1)-K*s
    high = m[:,0]+e.max(1)+K*s
    upper = m[:,1:]+e.max(1)[:,None,:]+K*s[:,None,:]
    upper[:,-2:] = m[:,-2:]+oe.max(2)+K*os
    limit = upper.max((0,1))
    limit[2] = upper[:,-2:,2].max()
    lo = low.min(0)
    hi = high.max(0)
    lo[3:] = (m.min(1)+e.min(1)-KCTL*s).min(0)[3:]
    hi[3:] = (m.max(1)+e.max(1)+KCTL*s).max(0)[3:]
    lo[3:] = np.minimum(lo,(m[:,-2:]+oe.min(2)-KCTL*os).min((0,1)))[3:]
    hi[3:] = np.maximum(hi,(m[:,-2:]+oe.max(2)+KCTL*os).max((0,1)))[3:]
    # Proper point-prediction log scores. Parameter uncertainty enters the
    # calibration above and the separately marginalized log scores below.
    lr = np.array([cho_solve((cholesky(v,lower=True),True),(u[0]-u[1:]).T).T
                   for u,v in zip(loc,x["raw"])])
    intercept = (.5*lr*(loc[:,0:1]+loc[:,1:])).sum(-1)
    x.update(axes=axes,lo=lo,hi=hi,limit=limit,projected=m,translations=e,sd=s,
             off_sd=os,off_e=oe,lr=lr,bias=intercept,ppm=2./np.abs(axes@x["w"]).sum(1))
    return dict(selected=name,candidates=search,temporal=temporal,critical=lo.tolist(),support=limit.tolist(),
                hi=hi.tolist(),ppm=x["ppm"].tolist(),tail=ALPHA,size=LEVEL)


def decision(x,stats,lr):
    ctl = ((stats[...,3:]>=x["lo"][3:])&(stats[...,3:]<=x["hi"][3:])).all(-1)
    reject = (stats[...,0]<x["lo"][0])&ctl
    halves = (stats[...,1]<x["lo"][1])&ctl
    line = (stats[...,2]>x["limit"][2])&ctl&(lr[...,-2:].min(axis=(-2,-1))>0.)
    support = line&(stats[...,0]>x["limit"][0])&(stats[...,0]<=x["hi"][0])
    support &= (stats[...,0]>=x["lo"][0])&(lr.min(axis=(-2,-1))>0.)
    return dict(controls=ctl,reject=reject,halves=halves,line=line,support=support)


def assess(x,z):
    measured = x["axes"]@z
    lr = x["lr"]@z-x["bias"]
    flags = {k:bool(v) for k,v in decision(x,measured,lr).items()}
    m,e,s = x["projected"],x["translations"],x["sd"]
    tail = ndtr((measured-m[:,0]-e.min(1))/s).max(0)
    high = ndtr((m+e.max(1)[:,None,:]-measured)/s[:,None,:])
    high[:,-2:] = ndtr((m[:,-2:]+x["off_e"].max(2)-measured)/x["off_sd"])
    # Densities relative to the same reference whitening, normalized in its rank.
    diagnostics = {}
    for iv,(noise,v,mu) in enumerate(zip(x["variants"],x["raw"],x["loc"])):
        L = cholesky(v,lower=True)
        r = z-mu
        q = np.sum(r*cho_solve((L,True),r.T).T,axis=1)
        lp = -.5*(q+2*np.log(L.diagonal()).sum()+len(z)*np.log(2*np.pi))
        np.testing.assert_allclose(lp[0]-lp[1:],lr[iv],rtol=0.,atol=1.e-8)
        marginal = np.zeros_like(lp)
        for idx,resid in enumerate(r):
            j = x["modes"][iv,max(0,idx-len(mu)+3)]
            chol = cholesky(v+j@j.T,lower=True)
            rss = resid@cho_solve((chol,True),resid)
            marginal[idx] = -.5*(rss+2*np.log(chol.diagonal()).sum()+len(z)*np.log(2*np.pi))
        diagnostics[noise] = {k:dict(q=a,abs_p=2.*min(chi2.sf(a,len(z)),chi2.cdf(a,len(z))),
                                      logp=b,gain=lp[0]-b,marginal=h,marginal_gain=marginal[0]-h)
                              for k,a,b,h in zip(x["names"],q,lp,marginal)}
    result = ("invalid_controls" if not flags["controls"] else "reject" if flags["reject"]
              else "support" if flags["support"] else "inconclusive")
    line_mu = m[0,0,2]-m[0,-2,2]
    return dict(result=result,flags=flags,preferred=x["names"][0],rank=len(z),
                stats=measured.tolist(),ppm=(x["ppm"]*measured).tolist(),
                lower=x["lo"].tolist(),upper=x["limit"].tolist(),
                p_refutation=tail[0],p_support=high[:,1:,0].max(),p_line=high[:,-2:,2].max(),
                amplitude=(measured[2]-m[0,-2,2])/line_mu,amplitude_sd=s[0,2]/line_mu,
                absolute=diagnostics)
