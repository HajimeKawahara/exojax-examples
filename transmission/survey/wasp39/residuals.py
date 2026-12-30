"""Posterior predictive checks for the native contrasts and fitted offsets."""
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

from detail import Detail, quantiles
from likelihood import OFFSET
from measure import CASES
from noise import segments
from posterior import draws
from score import table
from sensitivity import opened


def statistics(t,d):
    keep = segments(t["wG"],t["dG"])
    valid = [keep[:-lag]==keep[lag:] for lag in (1,2,4)]
    e = np.sqrt(1.-d.a)
    def compute(z):
        q = z*z
        standardized = np.abs(z)/e
        values = {"chi":q.sum(1),"NRS1":q[:,t["det"]==0].sum(1),
                  "NRS2":q[:,t["det"]==1].sum(1),"max":standardized.max(1),
                  "over3":(standardized>3.).sum(1)}
        for lag, ok in zip((1,2,4),valid):
            values["lag"+str(lag)] = (z[:,:-lag]*z[:,lag:])[:,ok].mean(1)
        return values
    return compute


def evaluate(jobs):
    out = Path(os.environ["W39_JOB"])
    _,t = opened()
    d = Detail(t)
    p,base,mu,ll,_ = draws(jobs,"all")
    n = len(d.j)
    gain = d.log_update(t["yG"],mu[:,:n])
    rng = np.random.default_rng(138)
    rows, params = [], []
    compute = statistics(t,d)
    mean_spectra = {}
    for j,case in enumerate(CASES):
        lw = ll[:,j]+base[:,j]
        w = softmax(lw)
        m = w@mu[:,:n]
        actual = compute(d(t["yG"]-m)[None,:])
        sims = []
        # Draw the atmosphere from the coarse posterior and project fresh noise.
        for _ in range(64):
            idx = rng.choice(len(w),256,p=w)
            noise = rng.standard_normal((len(idx),n))*d.e
            sims.append(compute(d(mu[idx,:n]-m+noise)))
        for key,value in actual.items():
            a = np.concatenate([s[key] for s in sims])
            tail = min((a>=value[0]).sum(),(a<=value[0]).sum())
            rows.append((case,key,value[0],*np.quantile(a,[.025,.5,.975]),min(1.,2.*(tail+1)/(1+len(a)))))
        for sampling,weight in (("B",lw),("N",lw+gain)):
            for k,label in enumerate(("D1","T","log_cloud","slope")):
                params.append((case,sampling,label,*quantiles(p[:,k],weight)))
            w = softmax(weight)
            avg = w@mu
            spec = np.split(avg,[n,n+len(t["yS"])])
            for b,y in zip(case,spec):
                if b=="G":
                    for det in (0,1):
                        keep = t["det"]==det
                        e = t["eG"][keep]
                        inv = 1./OFFSET**2+(1./e**2).sum()
                        y[keep] += ((t["yG"][keep]-y[keep])/e**2).sum()/inv
                else:
                    e = t["e"+b]
                    inv = 1./OFFSET**2+(1./e**2).sum()
                    y += ((t["y"+b]-y)/e**2).sum()/inv
                mean_spectra[f"{case}_{sampling}_{b}"] = y
    table(out,"diagnostics.csv","case check observed lower median upper tail",rows)
    table(out,"atmosphere.csv","case sampling parameter q16 q50 q84",params)
    np.savez(out/"means.npz",**mean_spectra)


if __name__=="__main__":
    evaluate(sys.argv[1:])
