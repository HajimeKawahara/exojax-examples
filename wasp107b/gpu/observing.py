"""Estimate discrimination costs and verify a prospective fixed-state test in both directions."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from forecast import read, ROOT, NOISE
from noise import chunks
from observations import Observation, inputs, total
from pairs import PRIMARY, required, power, projected, sample

SIZE = .00175  # Below 0.002 to resolve the false-positive margin by simulation.


def count(d,goal=.8,floor=0.):
    rate = (d/required(SIZE,goal))**2-floor**2
    return max(1,int(np.ceil(1./rate))) if rate>0. else None


def measured_design(d,rng):
    """Use the analytic threshold. Set the sample count before any simulated outcomes."""
    assert d>0.
    minimum = count(d)
    n = count(d,.801)
    checks = {}
    for visits in sorted({max(1,n-1),n}):
        dn = d*np.sqrt(visits)
        hit = sample(dn,SIZE,2000000,rng)
        miss = sample(0.,SIZE,2000000,rng)
        checks[visits] = dict(d=dn,power=power(dn,SIZE),alternative=hit,null=miss)
    assert min(v["lo"] for v in checks[n]["alternative"].values())>.80
    assert max(v["hi"] for v in checks[n]["null"].values())<.002
    return dict(size=SIZE,analytic_minimum=minimum,design=n,checks=checks,
                goals={str(goal):count(d,goal) for goal in (.5,.8,.9,.95)},
                floors={str(f):count(d,floor=f) for f in (0.,.01,.02,.05,.1,.2)},
                limiting_fraction=d/required(SIZE))


def margin(left,right):
    """Maximize separation between convex hulls of two finite instrument ensembles."""
    u,v = left.shape[1],right.shape[1]
    x = np.column_stack([left,-right])
    gram = x.T@x
    start = np.r_[np.ones(u)/u,np.ones(v)/v]
    constraint = np.array([np.arange(u+v)<u,np.arange(u+v)>=u],float)
    res = minimize(lambda w:w@gram@w,start,jac=lambda w:2.*gram@w,
        method="SLSQP",bounds=[(0.,1.)]*(u+v),
        constraints=dict(type="eq",fun=lambda w:constraint@w-1.,jac=lambda w:constraint),
        options=dict(ftol=1.e-12,maxiter=500))
    assert res.success,res.message
    direction = x@res.x
    direction /= np.linalg.norm(direction)
    # A certified achieved margin suffices, even if the search were approximate.
    return direction,float(min(direction@left)-max(direction@right))


def future(g,gas,pair,cal,models,fine,rng):
    c = total(g,"correlated")
    obs = Observation(np.zeros(len(c)),c,g["wave"])
    nuisance = np.column_stack([np.ones(len(c)),g["d"]])
    fit = read("isoMeans/fits.npz")
    time = np.load("work/noise2/scores.npz")["score"]
    spectra = {}
    for key in pair:
        i = list(cal["names"]).index(key)
        variations = np.stack([cal[v][:,i]-fine[key] for v in cal["variants"]],axis=1)
        spectra[key] = np.column_stack([y[:,None]+variations for y in (fine[key],models[key])])
    a,b = pair
    budget = json.loads((ROOT/"superfineIso/check.json").read_text())["line_budget"]
    out,channels = {},{}
    for mode in ("fixed","free_levels","local_atmosphere"):
        x = np.zeros((len(c),0))
        if mode!="fixed":
            x = nuisance
        if mode=="local_atmosphere":
            j = fit[a+"_native_jac"]
            x = np.column_stack([x,j])
        white = obs.white(x)
        center = fine[b]
        def residual(y):
            v = obs.white(y-center[:,None])
            return v-white@np.linalg.lstsq(white,v,rcond=1.e-10)[0]
        left,right = map(lambda k:residual(spectra[k]),pair)
        nominal = np.linalg.norm(left[:,0]-right[:,0])
        w,gap = margin(left,right)
        coeff = solve_triangular(obs.L.T,w,lower=False)
        sigmas = {v:float(np.sqrt(coeff@total(g,v)@coeff)) for v in NOISE}
        extra = coeff@(c-g["cov"])@coeff+np.sum((coeff@g["shared"])**2)
        series = coeff[None]@time
        sigmas["temporal"] = max(float(np.sqrt(np.sum(chunks(series,k)**2)+extra))
                                  for k in (1,10,20,40,80))
        worst = max(sigmas.values())
        # Bound the setting-dependent error of the two template locations.
        d = (gap-2.*budget*sigmas["base"])/worst
        assert d>0.,(mode,d)
        levels = {k:[float(np.min(coeff@y)),float(np.max(coeff@y))] for k,y in spectra.items()}
        np.testing.assert_allclose(levels[a][0]-levels[b][1],gap,rtol=1.e-5,atol=1.e-7)
        result = dict(nominal=nominal,robust=gap,protected=d,noise=sigmas,levels=levels,
                      visits_nominal=count(nominal),visits_protected=count(d),
                      signed_ppm=2.*gap/np.abs(coeff).sum(),
                      nominal_visits_at_full_size=int(np.ceil((required(.002)/nominal)**2)))
        if mode=="free_levels":
            test = measured_design(d,rng)
            n = test["design"]
            step = 2./np.abs(coeff).sum()
            test.update(sigma_ppm_along_weight=step*worst,asymptotic_floor_ppm=step*worst*test["limiting_fraction"],
                        critical_lower=levels[a][0]-budget*sigmas["base"]-required(SIZE,.5)*worst/np.sqrt(n),
                        critical_upper=levels[b][1]+budget*sigmas["base"]+required(SIZE,.5)*worst/np.sqrt(n))
            result["test"] = test
        out[mode] = result
        channels[gas+"_"+mode] = coeff
    return out,channels


def settings(gas,pair,grid,cal):
    a,b = (list(grid["names"]).index(k) for k in pair)
    report = {}
    for res in (300,950,2700,6000,12000,30000,100000):
        wave,noise = grid["wave"+str(res)],grid["sigma"+str(res)]
        for name in ("depth","static"):
            if name+str(res) not in grid:
                continue
            y = grid[name+str(res)]
            tab = {}
            for region,lo,hi in (("full",2.,6.),("CO",4.50,5.),("CH4",3.28,3.36)):
                m = (wave>=lo)&(wave<=hi)
                jac = np.column_stack([np.ones(m.sum()),wave[m]>3.77])/noise[m,None]
                delta = y[m,a]-y[m,b]
                d = float(projected(delta/noise[m],jac))
                tab[region] = dict(d=d,ideal_visits=count(d),power_one=power(d,SIZE),
                                   typical_ppm_per_resolution=float(np.median(noise[m])/np.sqrt(2)),
                                   required_ppm_per_resolution=float(np.median(noise[m])*d/(np.sqrt(2)*required(SIZE))))
            report[name+str(res)] = tab
    a,b = (list(cal["names"]).index(k) for k in pair)
    gap = cal["missing"][:,a]-cal["missing"][:,b]
    report["hypothetical_gaps"] = dict(n=len(gap),d=float(np.linalg.norm(gap/cal["missing_sigma"])))
    return report


def main():
    g = inputs()
    dest = Path(os.environ["MCEG_RESULT"])
    models = read("superfineIso/depths.npz")
    fine = read("fineIso/depths.npz")
    cal = read("calibrated/calibration.npz")
    grid = read("instruments/resolution.npz")
    y,channels,metrics = {},{},{}
    rng = np.random.default_rng(107538)
    for gas,pair in PRIMARY.items():
        result,w = future(g,gas,pair,cal,models,fine,rng)
        channels.update(w)
        result["spectral_resolution"] = settings(gas,pair,grid,cal)
        y[gas] = result
        n = result["free_levels"]["test"]["design"]
        metrics[gas] = dict(value=n,unit="independent transits")
        print(gas,n,result["free_levels"]["protected"],flush=True)
    np.savez(dest.with_name("weights.npz"),**channels)
    dest.with_name("requirements.json").write_text(json.dumps(y,indent=2))
    dest.write_text(json.dumps(dict(summary="Power and cost for specified pairs, with free detector levels. Inspect the floors and the local nuisance comparison.",
                      metrics=metrics)))


if __name__=="__main__":
    main()
