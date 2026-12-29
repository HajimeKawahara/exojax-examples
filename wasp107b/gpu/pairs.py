"""Oracle bounds for discrimination at fixed physical states and common Gaussian noise."""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtr, ndtri

from criteria import rate
from forecast import NOISE, ROOT, read
from observations import Conditional, TARGETS, inputs, matched, means, target_mask, total

FAMILY = {
    "CO": ("uniform","COcap","COstep","COsector","sulfurColor","color","noCO"),
    "CH4": ("CH4step","CH4sector","uniform","CH4power","sulfurColor","color","noCH4")}
PRIMARY = {k:a[:2] for k,a in FAMILY.items()}
SIZE = .01
PLANNED = .002


def power(d,size=SIZE):
    # For equal Gaussian covariance the log ratio is N(±d²/2, d²) at the two states.
    return ndtr(d+ndtri(size))


def required(size=PLANNED,goal=.8):
    return ndtri(goal)-ndtri(size)


def sample(d,size,n,rng):
    # Separate draws in both directions. The critical value is known exactly.
    return {k:rate(sign*rng.standard_normal(n)+d>-ndtri(size))
            for k,sign in (("forward",1),("reverse",-1))}


def projected(v,jac=None):
    if jac is not None:
        v = v-jac@np.linalg.lstsq(jac,v,rcond=1.e-9)[0]
    return np.linalg.norm(v,axis=0)


def columns(g,c,models,gas):
    b,n = matched(g)
    s,t = matched(g,.99)
    target = Conditional(g,c,target_mask(g,gas))
    def norm(y,mask):
        a = cholesky(c[np.ix_(mask,mask)],lower=True)
        return projected(solve_triangular(a,y[mask],lower=True))
    def bins(mask):
        m = means(g,c,mask)
        return projected(m.white(m.observe(models)))
    full = norm(models,np.ones(len(c),bool))
    raw,low = norm(models,n),bins(b)
    extra = np.sqrt(np.maximum(0.,raw**2-low**2))
    held = projected(target.white(target.project(models)))
    assert np.all(held<=extra+1.e-6)
    return dict(full=full,native=raw,bins=low,additional=extra,eligible=held,
                strict=norm(models,t),strict_bins=bins(s))


def state_difference(fits,a,b):
    def external(key):
        p = fits[key+"_p"]
        x = p[3:5] if key=="sulfurColor" else p[10:12]
        return x/np.array([.005,.02])
    return np.linalg.norm(external(a)-external(b))


def analysis(g,gas,models,ref,fit,responses=None,line_budget=0.):
    pairs = list(combinations(FAMILY[gas],2))
    def dy(table):
        return np.column_stack([table[a]-table[b] for a,b in pairs])
    delta = dy(models)
    numerical = dy(ref)-delta
    base = cholesky(total(g,"base"),lower=True)
    ext = np.array([state_difference(fit,*pair) for pair in pairs])
    out = {"-".join(k):dict(external=ext[i],scenarios={}) for i,k in enumerate(pairs)}
    for variant in (*NOISE,"optimistic"):
        c = ((g["cov"]-g["shared"]@g["shared"].T)*.95**2
             if variant=="optimistic" else total(g,variant))
        measurements = columns(g,c,delta,gas)
        L = cholesky(c,lower=True)
        white = lambda y:solve_triangular(L,y,lower=True)
        # Bound the operator norm from the base metric to the current metric.
        transform = white(base)
        line = 2.*line_budget*np.sqrt(np.linalg.norm(transform,1)*np.linalg.norm(transform,np.inf))
        err = projected(white(numerical))
        if responses:
            calib = {k:projected(white(dy(v))) for k,v in responses.items()}
        else:
            calib = {}
        for j,entry in enumerate(out.values()):
            data = {k:float(v[j]) for k,v in measurements.items()}
            data.update(grid_difference=err[j],line_sensitivity=line,d=np.hypot(ext[j],data["full"]),
                        oracle=power(np.hypot(ext[j],data["full"])),eligible_power=power(data["eligible"]))
            if calib:
                data["response"] = {k:v[j] for k,v in calib.items()}
            entry["scenarios"][variant] = data
    for key,item in out.items():
        data = item["scenarios"]
        upper = max(np.hypot(item["external"],max(v["full"],*v.get("response",{}).values(),0.)+
                             v["grid_difference"]+v["line_sensitivity"])
                    for v in data.values())
        item.update(envelope=upper,envelope_power=power(upper))
    return out


def run(calibration=None):
    dst = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    fit = read("isoMeans/fits.npz")|read("localChem/chemistry.npz")
    models = read("superfineIso/depths.npz")
    ref = read("fineIso/depths.npz")
    budget = json.loads((ROOT/"superfineIso/check.json").read_text())["line_budget"]
    responses = {}
    if calibration:
        a = read(calibration+"/calibration.npz")
        responses = {name:dict(zip(a["names"],a[name].T)) for name in a["variants"]}
    rng = np.random.default_rng(107596)
    metrics,result = {},{}
    for gas in TARGETS:
        result[gas] = rows = analysis(g,gas,models,ref,fit,responses,budget)
        for key,entry in rows.items():
            entry["envelope_mc"] = sample(entry["envelope"],SIZE,250000,rng)
            if key=="-".join(PRIMARY[gas]):
                metrics[gas] = dict(value=float(entry["envelope_power"]),unit="power")
                print(gas,key,entry["scenarios"]["correlated"],entry["envelope_mc"],flush=True)
    dst.with_name("power.json").write_text(json.dumps(result,indent=2))
    dst.write_text(json.dumps(dict(summary="Fixed-state Gaussian power ceilings. Check model viability, scope and the observing design.",metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
