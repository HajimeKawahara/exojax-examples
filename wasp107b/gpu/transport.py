"""A signed, one-directional test of a physical forecast on an independent transit."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtr, ndtri
from scipy.stats import chi2

from criteria import rate
from observing import margin

LEVEL = .0005
TAIL = .0004
K = -ndtri(TAIL)


def kernels(unc):
    # Condition on reported standard errors. Allow an overall increase,
    # a smaller scale and a positive short range covariance.
    distance = abs(np.subtract.outer(np.arange(len(unc)),np.arange(len(unc))))
    cov = np.diag(unc**2)
    return dict(reported=cov,narrow=.9**2*cov,broad=1.25**2*cov,
                correlated=1.25**2*(.85*cov+.15*np.outer(unc,unc)*np.exp(-distance/2.)))


def remove(x,y):
    return y-x@np.linalg.lstsq(x,y,rcond=1.e-10)[0]


def continuum(wave,degree):
    x = np.polynomial.legendre.legvander(2.*(wave-wave.min())/np.ptp(wave)-1.,degree)
    if degree==1 and wave.min()<2.89<wave.max():
        x = np.column_stack([x,wave>=2.893])
    return x


def critical(wave,err,left,right,degree):
    # All choices precede the visit. Scaling depends on uncertainties and
    # sampling. Neither the operator nor its sign uses the measured depths.
    assert np.isfinite(err).all() and np.all(err>0.)
    x = continuum(wave,degree)
    xw = x/err[:,None]
    difference = right[:,0]-left[:,0]
    s = remove(xw,difference/err)
    half = np.ones(len(wave))
    half[s.argsort()[:len(s)//2]] = -1.
    h = remove(xw,half)
    laws = kernels(err)
    candidates = {"matched":s/err,"halves":h/err}
    for key in ("reported","correlated"):
        L = cholesky(laws[key],lower=True)
        def white(m):
            return solve_triangular(L,m,lower=True)
        a,b = (remove(white(x),white(model-left[:,:1])) for model in (right,left))
        try:
            direction,gap = margin(a,b)
        except AssertionError:
            # A failed optimization supplies no direction. Both fixed
            # candidates remain available and are calibrated the same way.
            continue
        if gap>0.:
            candidates[key] = solve_triangular(L.T,direction,lower=False)
    axes = np.column_stack(list(candidates.values()))
    axes /= np.linalg.norm(err[:,None]*axes,axis=0)
    np.testing.assert_allclose(axes.T@x,0.,atol=1.e-9)
    assert (axes.T@difference>0.).all()
    sigma = np.array([np.sqrt(((c@axes)*axes).sum(0)) for c in laws.values()])
    location,b = left.T@axes,right.T@axes
    threshold = location.max(0)+K*sigma.max(0)
    power = ndtr((b[:,None,:]-threshold)/sigma[None])
    best = power.min((0,1)).argmax()
    take = [best,1]
    search = dict(zip(candidates,power.min((0,1)).tolist()))
    axes,location,b,sigma,power = (a[...,take] for a in (axes,location,b,sigma,power))
    return axes,x,laws,dict(selected=list(candidates)[best],search=search,
        limit=threshold[take].tolist(),preferred=location.tolist(),
        rival=b.tolist(),sigma=sigma.tolist(),power=power.tolist(),minimum=power.min((0,1)).tolist(),
        ppm_factor=(2./np.abs(axes).sum(0)).tolist())


def calibrate(record,seed,n=2000000):
    rng = np.random.default_rng(seed)
    worst = np.asarray(record["minimum"])
    result = {}
    for i,key in enumerate(("forecast","halves")):
        z = rng.standard_normal(n)
        result[key] = dict(size=rate(z>K),positive=rate(z+8.>K),
                           worst=rate(z>-ndtri(worst[i])))
        assert result[key]["size"]["hi"]<=LEVEL and result[key]["positive"]["lo"]>=.95
    return result


def measure(wave,err,y,left,right,degree):
    axes,x,laws,r = critical(wave,err,left,right,degree)
    stats = y@axes
    v = np.asarray(r["preferred"])
    sigma = np.asarray(r["sigma"])
    p = ndtr((v.max(0)-stats)/sigma).max(0)
    # Test the residual orthogonal to the space of the two physical spectra
    # and calibration displacements. Project away the common intercept.
    nuisance = np.column_stack([x,left-left[:,:1],right-left[:,:1]])
    tests = {}
    for k,c in laws.items():
        L = cholesky(c,lower=True)
        def white(m):
            return solve_triangular(L,m,lower=True)
        design = white(nuisance)
        u,s,_ = np.linalg.svd(design,full_matrices=False)
        rank = int(np.sum(s>s.max()*1.e-10))
        u = u[:,:rank]
        z = white(y-left[:,0])
        q = np.linalg.norm(z-u@(u.T@z))**2
        n = len(z)-rank
        assert n>=10
        r2 = remove(white(x),white(np.column_stack([y[:,None]-left,y[:,None]-right])))
        fit = np.sum(r2*r2,axis=0)
        f = (len(y)-len(x[0]))
        tests[k] = dict(control=q,df=n,p=2.*min(chi2.sf(q,n),chi2.cdf(q,n)),
                        fit=fit.tolist(),fit_df=f,
                        fit_p=(2.*np.minimum(chi2.sf(fit,f),chi2.cdf(fit,f))).tolist())
    ok = max(t["p"] for t in tests.values())>=.001
    r.update(stats=stats.tolist(),p=p.tolist(),checks=tests,controls=bool(ok),
             result="invalid" if not ok else "reject" if stats[0]>r["limit"][0] else "inconclusive")
    return r
