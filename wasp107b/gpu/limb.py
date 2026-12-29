"""Forecast ingress and egress using synthetic light curves only."""
import json
import os
from pathlib import Path
import sys

import catwoman
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
from scipy.special import ndtr,ndtri

from criteria import rate
from forecast import read
from noise import design,flux
from observations import inputs,means,total,Observation
from observing import SIZE


def simulate(t,t0,q,depth,angle,delta=300.,fac=.004):
    p = catwoman.TransitParams()
    p.t0,p.per,p.a,p.inc = t0,5.7214742,18.0923,89.63105827109803
    p.ecc,p.w,p.phi = 0.,90.,angle
    p.limb_dark = "quadratic"
    p.u = [2*np.sqrt(q[0])*q[1],np.sqrt(q[0])*(1-2*q[1])]
    p.rp,p.rp2 = np.sqrt((depth+np.array([1.,-1.])*delta/2.)*1.e-6)
    m = catwoman.TransitModel(p,t,fac=fac,supersample_factor=7,exp_time=18.04/86400.)
    f = m.light_curve(p)
    p.rp,p.rp2 = p.rp2,p.rp
    return (f-m.light_curve(p))*1.e6/(2.*delta)


def response(g):
    x = np.load("work/noise2/scores.npz")
    n = len(g["wave"])
    ratio,timing = np.empty((2,n))
    cases = {"reference":(20736.,90.),"smaller":(19000.,90.),"larger":(23000.,90.),
             "fine":(20736.,90.,100.,.002),"oblique":(20736.,45.),"polar":(20736.,0.)}
    signals = {k:np.empty(n) for k in cases}
    for j,d in enumerate(x["fit"]):
        use = (g["block"]+5*g["d"])==j
        t,t0 = x["time"][int(j>=5)],float(x["t0"])
        q = least_squares(lambda v:(flux(t,.144,t0,*v)-d[1])*1.e6,[.2,.4],bounds=(0.,1.)).x
        a,h = design(t,t0,q)
        np.testing.assert_allclose(a,d.T,atol=1.e-6)
        shapes = np.stack([simulate(t,t0,q,*args) for args in cases.values()])
        w = x["error"][use].astype(float)**-2
        # Remove depth, normalization and trend independently for each column.
        m = np.linalg.inv(d@(w[:,:,None]*a))
        s = shapes[0]
        rest = s-np.einsum("ij,ijk->ik",(w*s)@a,m)@d
        norm = np.sum(w*rest**2,axis=1)
        coefficient = w*rest/norm[:,None]
        np.testing.assert_allclose(coefficient@a,0.,atol=1.e-7)
        np.testing.assert_allclose(coefficient@s,1.,atol=1.e-7)
        np.testing.assert_allclose(np.sqrt(m[:,0,0])*1.e6,x["formal"][use],rtol=1.e-5)
        timing[use] = (coefficient@h[0])*1.e6/86400.
        ratio[use] = 1./np.sqrt(norm*m[:,0,0])
        for k,z in zip(cases,shapes):
            signals[k][use] = coefficient@z
    return ratio,timing,signals


def experiment(d,rng):
    # Both limb orientations count. Reject the pair when the signal is near zero.
    k = -ndtri(SIZE/2.)
    n = int(np.ceil(((k+ndtri(.9005))/d)**2))
    checks = {}
    for count in (n-1,n):
        gap = np.sqrt(count)*d
        z,w = rng.standard_normal((2,2000000))
        checks[count] = dict(power_symmetric=rate(np.abs(z)<gap-k),power_sector=rate(np.abs(w+gap)>k),
                             size_symmetric=rate(np.abs(z)>k),size_sector=rate(np.abs(w+gap)<gap-k),
                             analytic_symmetric=2*ndtr(gap-k)-1.,analytic_sector=ndtr(gap-k)+ndtr(-gap-k))
    rec = checks[n]
    assert min(rec[x]["lo"] for x in ("power_symmetric","power_sector"))>.8
    assert max(rec[x]["hi"] for x in ("size_symmetric","size_sector"))<.002
    return dict(d=d,design=n,critical=k,checks=checks)


def main(case="basic"):
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    f = read("isoLayers/jacobian.npz")
    ratio,time,response_map = response(g)
    def covariance(case):
        c = total(g,case,0.)-g["shared"]@g["shared"].T
        return c*np.outer(ratio,ratio)
    noise = {k:covariance(k) for k in ("correlated","broad","formal")}
    c = noise["correlated"]
    native = Observation(g["wave"],c,g["wave"],mask=g["use"])
    nuisance = np.column_stack([x*(g["d"]==d) for d in (0,1) for x in (1.,g["wave"],time)])
    rng = np.random.default_rng(10750109+["basic","--extended","--derivatives"].index(case))
    result,metrics = {},{}
    for gas in ("CO","CH4"):
        signal = f[gas+"sector_asymmetry"]
        modes = nuisance
        if case!="basic":
            # Multi-band limb measurements motivate allowing other gases,
            # clouds and temperature to differ between ingress and egress.
            jac = np.delete(f["uniform_jac"][:,:10],5 if gas=="CO" else 6,axis=1)
            modes = np.column_stack([modes,jac])
            if case=="--extended":
                # These refitted directions include a change of the target gas.
                ref = read("isoMeans/fits.npz")
                stress = read("stress/fits.npz")
                modes = np.column_stack([modes,ref["color_y"]-ref["uniform_y"],
                                         stress["spot_y"]-stress["base_y"]])
            else:
                # Change the cloud exponent at fixed gas fractions.
                modes = np.column_stack([modes,read("responses/jacobian.npz")["color_jac"][:,-1]])
        for label,obs in (("columns",native),("bins",means(g,c))):
            j = obs.white(obs.observe(modes))
            j /= np.linalg.norm(j,axis=0)
            z = obs.white(obs.observe(signal))
            a = z-j@np.linalg.lstsq(j,z,rcond=1.e-10)[0]
            v = solve_triangular(obs.L.T,a/np.linalg.norm(a),lower=False)
            axis = np.zeros(len(c))
            if obs.project is None:
                axis[obs.mask] = v
            else:
                axis = obs.project.T@v
            np.testing.assert_allclose(axis@nuisance,0.,atol=1.e-7)
            sizes = {k:np.sqrt(axis@cov@axis) for k,cov in noise.items()}
            amplitudes = {k:axis@(signal*r) for k,r in response_map.items()}
            assert abs(amplitudes["fine"]-amplitudes["reference"])<.01
            d = min(amplitudes[k] for k in ("reference","smaller","larger","fine"))/max(sizes.values())
            spec = experiment(d,rng)
            key = gas+"_"+label
            print(key,amplitudes,sizes,spec["design"],flush=True)
            metrics[key] = dict(value=spec["design"],unit="transits")
            result[key] = dict(amplitudes=amplitudes,noise=sizes,test=spec)
    result["time_uncertainty_ratio"] = np.percentile(ratio,[5,50,95]).tolist()
    dest.with_name("geometry.json").write_text(json.dumps(result,indent=2))
    dest.write_text(json.dumps(dict(summary="Synthetic ingress and egress for a spatially segregated sector. No measured flux or new data reduction.",
                                   metrics=metrics)))


if __name__=="__main__":
    main(*sys.argv[1:])
