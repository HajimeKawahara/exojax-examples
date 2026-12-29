"""Build and verify extra likelihoods in a shared sampling distribution."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from errors import selected
from marginal import LABELS, DELETED, likelihood, spots
from native import archived
from passbands import U, VISITS
from solve import activity


def check():
    sample = archived()
    rows = np.linspace(0,len(sample["p"])-1,7,dtype=int)
    terms = likelihood(96,svd=True,windows=True)
    f,w = spots(96)
    c = activity(3400)[1][:,None]
    colors = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
    errors = []
    for i in rows:
        y = sample["y"][i]
        m = y[:,None]*colors
        cache = {}
        def part(rule,key):
            obs = selected(rule)
            v = obs.obs[key]
            if v not in cache:
                r = v.white(v.data[:,None]-v.observe(m[obs.ix[key]]))
                cache[v] = logsumexp(w-.5*np.sum(r*r,axis=0))
            return cache[v]
        values = []
        for tag in DELETED:
            law,sub = tag.split("-")
            if sub=="both":
                a = sum(part(law+("-six" if k=="MIRI" else "-four"),k) for k in VISITS)
            else:
                a = sum(part(tag,k) for k in VISITS)
            values.append(a)
        error = abs(np.asarray(terms(y))-np.r_[sample["ll"][i],values])
        assert error.max()<1.e-6,error
        errors.append(error)
    print("Verified",np.max(errors),flush=True)
    return np.max(errors,axis=0).tolist()


def run(calibration="uGasB3"):
    dest = Path(os.environ["MCEG_RESULT"])
    def read(job,tag):
        return json.loads((U/job/(tag+".json")).read_text())
    initial = read(calibration,"stats")
    assert initial["model"]=="gas" and initial["usable"] and initial["labels"]==LABELS
    pilot = read("uPilotForecast","predictions")
    ref = read("uQuad","quadrature")["references"]
    # Pilot estimates guide sampling only. Prioritize the three matched
    # Edge columns and the Edge and Transfer complement measurements.
    z = np.array(initial["log_z"])
    training = np.array([pilot[k]["log_train"] for k in DELETED])
    full = -z+np.array([1.,1.,1.,0.,0.,0.,-1.,-1.,-1.,-1.,-1.])
    shifts = {"gas":np.r_[full,-training]}
    # Approximate profile differences from the retained fits, allowing
    # for a smaller prior penalty on removing the extra gas parameter.
    delta = np.array([4.,8.,9.,0.,1.,8.,8.,0.])
    no = full+np.array(ref["gas"])-np.array(ref["noCS2"])-2.
    shifts["noCS2"] = np.r_[no,delta-training]
    targets = {k:np.round(v,1).tolist() for k,v in shifts.items()}
    assert all(len(v)==len(LABELS)+len(DELETED) for v in targets.values())
    record = dict(calibration=calibration,labels=LABELS,extra=DELETED,targets=targets,max_error=check())
    dest.with_name("stats.json").write_text(json.dumps(record))
    dest.write_text(json.dumps(dict(summary="Check all likelihoods, set fixed proposal shifts for the full and deleted spectra. No model evidence.")))


if __name__=="__main__":
    run(*sys.argv[1:])
