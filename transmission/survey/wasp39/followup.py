"""Report new integrations separately from the one recorded predictive test."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from methods.shared_evidence.integrals import summarize
from scipy.special import logsumexp

from coverage_check import compare as coverage, density, load
from detail import Detail, paired, quantiles
from measure import CASES, GASES
from model import transform
from posterior import draws
from precision import covariance
from refit import compressed, projectors
from run import WORK
from score import read_forecast, table
from sensitivity import opened, Variants, diagnostics, compare


def separate(jobs, model):
    """Check the balance weights with disjoint estimates of the two integrals."""
    runs = []
    for job in jobs:
        path = WORK/job
        with (path/"balance.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["model"]==model and r["design"]!=job]
        designs = list(dict.fromkeys(r["design"] for r in rows))
        assert len(designs)==2
        lookup = {(r["design"],r["case"]):r for r in rows}
        runs.append([float(lookup[d,c]["lnZ_"+key])
                     for d,key in zip(designs,("B","N")) for c in CASES])
    return np.logaddexp.reduce(runs,axis=0)-np.log(len(jobs))


def transfer(job, model, p, ll, gain):
    """Measure whether the other design samples the donor's high-mass regions."""
    names = json.loads((WORK/job/"replay.json").read_text())[model]["proposal"]
    blocks = [load(name,model) for name in names]
    stops = np.cumsum([0]+[len(b[1]) for b in blocks])
    assert len(names)==4 and stops[-1]==len(p)
    for i,(_,x,v,_) in enumerate(blocks):
        rows = slice(stops[i],stops[i+1])
        np.testing.assert_array_equal(transform(x,model),p[rows])
        rate = density(blocks[(i+2)%4][0],x)
        for j in ([0] if i%2==0 else [1,2]):
            target = ll[rows,j]+(gain[rows] if i>=2 else 0.)
            z = logsumexp(v+target)
            stats = coverage(v,target,rate,z,threshold=.1)
            w = v+target-z
            medians = [quantiles(p[rows,k],w)[1] for k in (1,6)]
            rich = np.exp(w[p[rows,6]>-2.]).sum()
            yield (job,model,CASES[j],"N" if i>=2 else "B",z,*medians,rich,*stats)


def evaluate(lock,*jobs):
    out = Path(os.environ["W39_JOB"])
    root,t = opened()
    d = Detail(t)
    original = {(r["gas"],r["case"]):float(r["update"])
                for r in csv.DictReader((root/"scores.csv").open())}
    _,f = read_forecast(WORK/lock)
    white = projectors(f["filters"],d)
    y = d(t["yG"])
    design = np.hstack((-np.eye(3),np.eye(3)))
    rows, variants, fits, support = [], Variants(t), {}, []
    for name in ("all","H2O","CO2"):
        p,base,pred,ll,run = draws(jobs,name)
        g = pred[:,:len(y)]
        c = d.log_update(t["yG"],g)
        est = paired(base,ll,c)
        split = separate(jobs,name)
        for i,job in enumerate(jobs):
            use = run==i
            support.extend(transfer(job,name,p[use],ll[use],c[use]))
        cov = covariance(jobs,name,base,np.exp(est.log_weights))
        five = summarize(base+ll+compressed(g,d,y,white))
        replicas = np.stack([paired(base[run==r],ll[run==r],c[run==r]).log_z
                             for r in range(len(jobs))])
        v = np.vstack([variants(pred[k:k+256]) for k in range(0,len(p),256)])
        color = np.log(6./(1.-np.exp(-6.)))-p[:,3]
        cool = np.where(p[:,1]<=1300.,np.log(750./700.),-np.inf)
        # Replace only the CO prior on its original interval, -8 to -1 in log10.
        x = p[:,6]
        linear = np.log(7.*np.log(10.)/(.1-1.e-8))+x*np.log(10.)
        decreasing = np.log(7.*np.log(2.)/(1.-2.**-7))-(x+8.)*np.log(2.)
        priors = np.column_stack((color,cool,linear,decreasing))
        v = np.concatenate((v,v[:,0:1]+priors[:,:,None]),axis=1)
        fits[name] = diagnostics(v,base,run)
        norm = np.r_[np.zeros(3),np.full(3,.5*y@y)]
        np.testing.assert_allclose(fits[name]["z"][0]+norm,est.log_z,atol=1.e-7,rtol=0.)
        print(name,len(p),np.round(est.ess),np.round(five.ess),flush=True)
        if name=="all":
            full,c0,f0,r0,s0 = est,cov,five,replicas,split
            abundance = []
            for j,case in enumerate(CASES):
                for k,gas in enumerate(GASES,4):
                    a,b = [quantiles(p[:,k],est.log_weights[:,l]) for l in (j,j+3)]
                    abundance.append((gas,case,*a,*b,b[1]-a[1]))
            table(out,"abundance.csv","gas case B16 B50 B84 N16 N50 N84 shift",abundance)
            continue
        odds = full.log_z-est.log_z
        change = design@odds
        check = design@(s0-split)
        span = np.ptp((r0-replicas)@design.T,axis=0)
        uncertainty = design@(c0+cov)@design.T
        for j,case in enumerate(CASES):
            ids = [j,j+3]
            ess = min(min(x.ess[ids]) for x in (est,full))
            peak = max(max(x.peak[ids]) for x in (est,full))
            compact = f0.log_z[j]-five.log_z[j]-odds[j]
            se = np.sqrt(max(0.,uncertainty[j,j]+uncertainty[0,0]-2*uncertainty[j,0]))
            stable = ess>=200 and peak<=.05 and span[j]<=max(.5,.1*abs(change[j]))
            rows.append((name,case,original[name,case],*odds[ids],change[j],change[j]-change[0],
                         np.sqrt(uncertainty[j,j]),se,span[j],ess,peak,stable,check[j],compact,
                         min(f0.ess[j],five.ess[j]),max(f0.peak[j],five.peak[j])))
    table(out,"verification.csv","gas case locked_update lnK_B lnK_N update interaction se_update "
          "se_interaction replicate_span min_ess peak stable split_update five_filter_update "
          "min_filter_ess filter_peak",rows)
    table(out,"support.csv","repeat model case donor lnZ T50 logCO50 p_CO_above_1pct "
          "mass_fraction expected_draws outside_log_fraction mass_ess draws_ess",support)
    compare(out,[*variants.settings,"cloud","T1300","linearCO","halfCO"],fits)


if __name__=="__main__":
    evaluate(*sys.argv[1:])
