"""Calibrated checks for spectra fitted under a local Gaussian model."""
import numpy as np
from scipy.special import ndtri

from exojax.utils.information import orthramp
from criteria import rate
from model import SCALE, START


def diagnostic(obs, sol, candidates, ld, nsim=9999, seed=10724, native=False):
    # Refit the tangent space in every simulation, including Gaussian constraints.
    r = np.r_[obs.residual(sol.y), (sol.p[10:12]-START[10:12])/SCALE[10:12], 0.]
    j = sol.jac*SCALE[sol.free]
    names = list(candidates)
    f = np.column_stack(list(candidates.values()))
    a = np.vstack([obs.white(obs.observe(f)), np.zeros((3,len(names)))])
    calc = orthramp(r,j,a,np.ones_like(r))
    u = np.linalg.svd(j,full_matrices=False)[0][:,:int(calc["rank"])]
    rng = np.random.default_rng(seed)
    z = np.column_stack([r,rng.normal(size=(len(r),nsim))])
    z[-1] = 0.
    z -= u @ (u.T @ z)
    norm = np.sqrt(np.asarray(calc["q"]))
    line = np.asarray(calc["normal_responses"]).T @ z / np.where(norm>0.,norm,1.)[:,None]
    np.testing.assert_allclose(line[norm>0.,0],np.asarray(calc["z"])[norm>0.],atol=2.e-5)
    scores = [abs(x) for x in line]
    labels = names.copy()
    ranges = [None for _ in names]
    rows = {}
    # Four absolute detector checks plus the joint deviance, Bonferroni at 5%.
    def envelope(y):
        lo,mid,hi = np.quantile(y[1:],[.005,.5,.995])
        return dict(value=float(y[0]),interval=[lo,mid,hi],ok=bool(lo<=y[0]<=hi))

    def peak(name, stat, axis):
        k = np.argmax(abs(stat[:,0]))
        scores.append(abs(stat).max(0))
        labels.append(name)
        ranges.append(np.asarray(axis[k]).tolist())

    for d in (0,1):
        ix = np.flatnonzero(obs.d==d)
        sub = z[ix]
        lev = (u[ix]*u[ix]).sum(1)
        wave = obs.wave[ix]
        rows[str(d+1)] = dict(n=len(ix),dof=float(len(ix)-lev.sum()),
                              deviance=envelope((sub*sub).sum(0)),
                              coverage90=envelope((abs(sub)<ndtri(.95)*np.sqrt(1.-lev[:,None])).mean(0)))
        csum = np.vstack([np.zeros(sub.shape[1]),np.cumsum(sub,axis=0)])
        for width in ([1,2,3,4,6,8,12,16,24,32,48,64,96] if native else [1,2,4,8,16,32]):
            stat = (csum[width:]-csum[:-width])/np.sqrt(width)
            peak(f"NRS{d+1}_sum{width}",stat,np.c_[wave[:len(stat)],wave[width-1:]])
        lags = np.arange(1,21)
        ac = [(sub[:-k]*sub[k:]).sum(0)/np.sqrt(len(ix)-k) for k in lags]
        peak(f"NRS{d+1}_lag",np.array(ac),lags)
        for width in ([6,24,48] if native else [2,4,8]):
            k = np.flatnonzero(np.diff(ld[ix]))+1
            k = k[(k>=width)&(k+width<=len(ix))]
            if len(k):
                delta = csum[k+width]+csum[k-width]-2.*csum[k]
                peak(f"NRS{d+1}_limb{width}",delta/np.sqrt(2.*width),wave[k])
    stats = np.stack(scores)
    order = stats[:,0].argsort()[::-1]
    mx = stats.max(0)
    def describe(k):
        return dict(search=labels[k],location=ranges[k],stat=stats[k,0],
                    p=float((1+np.sum(mx[1:]>=stats[k,0]))/(nsim+1)))
    return dict(detectors=rows,joint=envelope((z*z).sum(0)),nsim=nsim,
                peak=describe(order[0]),null95=np.quantile(mx[1:],.95),
                fwer=rate(mx[1:]>=mx[0]),top=[describe(i) for i in order[:8]],
                candidates={name:dict(z=line[i,0],q=norm[i]**2,p=describe(i)["p"])
                            for i,name in enumerate(names)})
