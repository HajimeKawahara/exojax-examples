"""Prospective discrimination at fixed spectral photon density with velocity registration."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np

from instruments import photon_grid, project, C
from observations import inputs
from observing import margin, measured_design, count, SIZE
from pairs import PRIMARY, required


def compare(y,names,noise,wave,pair,mask,rng):
    i,k = [names.index(m) for m in pair]
    s = noise[mask]
    # Fit unrestricted offsets on either side of the existing detector gap.
    design = np.c_[np.ones(mask.sum()),wave[mask]>3.77]/s[:,None]
    def residual(j):
        w = (y[mask,j]-y[mask,k,:1])/s[:,None]
        return w-design@np.linalg.lstsq(design,w,rcond=1.e-11)[0]
    a,b = residual(i),residual(k)
    w,gap = margin(a,b)
    row = w/s
    interval = lambda j:[min(row@y[mask,j]),max(row@y[mask,j])]
    lo,hi = interval(i),interval(k)
    np.testing.assert_allclose(lo[0]-hi[1],gap,atol=1.e-6)
    base = np.linalg.norm(a[:,0]-b[:,0])
    grid = np.linalg.norm(a[:,0]-b[:,0]-a[:,1]+b[:,1])
    result = dict(d=base,grid=grid,gap=gap,analytic_min=count(max(0.,gap)),
                  sigma_ppm_per_resolution=np.median(s)/np.sqrt(2.),a=lo,b=hi,
                  max_coherent_bias_ppm=.5*gap/np.sum(abs(row)))
    if gap>0. and rng is not None:
        # Reserve a factor 1.10 on random errors and a measured grid difference.
        d = (gap-grid)/1.1
        if d>0.:
            test = measured_design(d,rng)
            z = 1.1*required(SIZE,.5)/np.sqrt(test["design"])+.5*grid
            test.update(lower=lo[0]-z,upper=hi[1]+z,
                        required_ppm_per_resolution=result["sigma_ppm_per_resolution"]*1.1*d/required(SIZE))
            result["test"] = test
    return result,row


def identify(y,names,noise,wave,rng):
    from ensemble import PAIRS,guaranteed,validate
    stats,weights = {},{}
    for pair in PAIRS:
        s,w = compare(y,names,noise,wave,pair,wave>0.,None)
        k = "-".join(pair)
        stats[k],weights[k] = s,w
    d = np.array([(s["gap"]-s["grid"])/1.10 for s in stats.values()])
    assert d.min()>0.
    n = count(d.min())
    while min(guaranteed(d,n).values())<.803:
        n += 1
    tests = {j:validate(d,j,rng) for j in (max(1,n-1),n)}
    assert min(tests[n]["lower"].values())>.8 and tests[n]["size_bound"]<.01
    print("Complete discrimination",n,"worst pair",PAIRS[d.argmin()],tests[n]["lower"],flush=True)
    return dict(pairs=stats,design=n,checks=tests),weights


def run(multiple=False):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    names = [key for pair in PRIMARY.values() for key in pair]
    if multiple:
        from ensemble import STATES
        names = list(STATES)
    def spectra(source):
        f = np.load("work/gpu/"+source+"/spectra.npz")
        if multiple and source=="doubleA":
            b = np.load("work/gpu/doubleB/spectra.npz")
            np.testing.assert_array_equal(f["nu"],b["nu"])
        return f["nu"],np.column_stack([f[key] if key in f else b[key] for key in names])
    x = spectra("fineIso")
    u = spectra("doubleA")
    results,coeff,metrics = {},{},{}
    rng = np.random.default_rng(107259+multiple)
    for r in (30000,100000):
        edges,noise = photon_grid(g,r)
        wave = edges.mean(0)
        ensemble = {}
        for name,factor,shift,temp in (("base",1.,0.,4400),("double",1.,0.,4400),
                  ("wide",.90,0.,4400),("narrow",1.10,0.,4400),
                  ("red",1.,1.,4400),("blue",1.,-1.,4400),("cool",1.,0.,4000),
                  ("hot",1.,0.,4500)):
            ensemble[name] = project(*(u if name=="double" else x),edges*np.exp(shift/C),
                  r*factor,order=7,temp=temp,velocity_samples=33,aligned=True)
        y = np.stack(list(ensemble.values()),axis=-1)
        if multiple:
            trial,w = identify(y,names,noise,wave,rng)
            results[r] = dict(variants=list(ensemble),**trial)
            coeff.update({str(r)+k:v for k,v in w.items()})
            coeff[str(r)+"wave"] = wave
            metrics["all"+str(r)] = dict(value=trial["design"],unit="equivalent transits")
            continue
        d = dict(variants=list(ensemble))
        for gas,pair in PRIMARY.items():
            low,high = (4.50,5.) if gas=="CO" else (3.28,3.36)
            for region,mask in (("full",wave>0.),("band",(wave>=low)&(wave<=high))):
                key = gas+"_"+region
                stat,row = compare(y,names,noise,wave,pair,mask,rng)
                d[key] = stat
                coeff[str(r)+key] = np.stack([wave[mask],noise[mask],row])
                n = stat.get("test",{}).get("design")
                print(r,key,"d",stat["d"],"protected gap",stat["gap"],"n",n,flush=True)
                if n is not None:
                    metrics[str(r)+key] = dict(value=n,unit="equivalent transits")
        results[r] = d
    np.savez(dest.with_name("weights.npz"),**coeff)
    dest.with_name("design.json").write_text(json.dumps(results,indent=2))
    dest.write_text(json.dumps(dict(summary="Velocity-registered observation forecasts at fixed photon density. Assess feasibility and wavelength access.",
                                   metrics=metrics)))


if __name__=="__main__":
    run("--multiple" in sys.argv)
