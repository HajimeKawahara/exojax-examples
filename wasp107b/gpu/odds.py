"""Normalize priors, compare independent evidence estimates and summarize marginal support."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from forecast import read

MODELS = ("uniform","noCO","noCH4")
PARS = "T H2O CO2 CO CH4 SO2 NH3 H2S CO_over_CO2 CH4_over_water CO2_over_water SO2_over_water".split()
PAIRS = (("means","native"),("strictMeans","strictNative"),("gridMeans","gridNative"))


@lru_cache
def prior_mass(dim,floor):
    rng = np.random.default_rng(1076520)
    passed = 0
    for _ in range(40):
        z = rng.uniform(floor,-.5,(50000,dim))
        passed += int(np.sum(np.sum(10.**z,axis=1)<=.75))
    return passed/2.e6


def summarize(f,floor,full):
    p,g = f["points"],f["gas"]
    select = np.min(p[:,g],axis=1)>=floor
    p,lw = p[select],f["log_weights"][select]
    frac = logsumexp(lw,axis=0)
    lw = lw-frac
    w = np.exp(lw)
    mass = prior_mass(len(g),floor)
    norm = len(g)*np.log(11.5/(-.5-floor))-np.log(mass)
    z = f["log_evidence"]+frac+norm
    labels = list(f["labels"])
    axes = np.column_stack([p[:,1],p[:,3:10],p[:,5]-p[:,4],p[:,6]-p[:,3],p[:,4]-p[:,3],p[:,7]-p[:,3]])
    out = {}
    for i,key in enumerate(labels):
        row = dict(log_z=z[i],ess=1./(w[:,i]@w[:,i]),max_weight=w[:,i].max(),prior_mass=mass)
        if full:
            q = np.quantile(axes,[.025,.16,.5,.84,.975],axis=0,weights=w[:,i],method="inverted_cdf")
            row["quantiles"] = dict(zip(PARS,q.T.tolist()))
        out[key] = row
    for a,b in PAIRS:
        i,j = labels.index(a),labels.index(b)
        out[b]["information"] = w[:,j]@(lw[:,j]-lw[:,i])
    return out


def run(*jobs):
    dest = Path(os.environ["MCEG_RESULT"])
    assert len(jobs)%3==0
    records,metrics = {},{}
    for i in range(0,len(jobs),3):
        rep = jobs[i]
        records[rep] = {}
        for floor in (-12,-9):
            fit = {key:summarize(read(job+"/posterior.npz"),floor,key=="uniform")
                   for job,key in zip(jobs[i:i+3],MODELS)}
            gains = {}
            for gas in ("CO","CH4"):
                gains[gas] = {k:v["log_z"]-fit["no"+gas][k]["log_z"] for k,v in fit["uniform"].items()}
                for a,b in PAIRS:
                    gains[gas][b+"_conditional"] = gains[gas][b]-gains[gas][a]
                if floor==-12:
                    for k in ("FIREFLy","means","native","native_conditional"):
                        metrics[rep+"_"+gas+"_"+k] = dict(value=gains[gas][k],unit="nat")
            records[rep][str(floor)] = dict(log_bf=gains,models=fit)
            print(rep,floor,{gas:np.round(list(row.values()),3) for gas,row in gains.items()},
                  "min ESS",min(r["ess"] for obj in fit.values() for r in obj.values()),flush=True)
    dest.with_name("comparison.json").write_text(json.dumps(records,indent=2))
    dest.write_text(json.dumps(dict(summary="Prior-normalized log Bayes factors, weighted posterior support and information on paired masks. Compare runs.",
                                   metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
