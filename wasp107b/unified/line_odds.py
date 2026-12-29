"""Compare methane forecasts on each set of correlated line simulations."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest


def run(table,*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    root = out.parent.parent
    with (root/table/"integrals.csv").open() as f:
        entries = {(r["source"],r["view"]):float(r["log_z"]) for r in csv.DictReader(f)
                   if r["supported"]=="True"}
    forecasts = {}
    for spec in jobs:
        job,name,src = spec.split("/")
        a = dict(np.load(root/job/"cross.npz"))
        z = entries[src,"Mix-Clean/add_lines"]-entries[src,"Mix-means"]
        np.testing.assert_allclose(a.pop("measured"),z,atol=1.e-8,rtol=0.)
        forecasts[src] = (name,z,a)
    results = {}
    for gas,(g,x,a) in forecasts.items():
        for drop,(h,y,b) in forecasts.items():
            if not (gas.startswith("uGas") and drop.startswith("uCH4")):
                continue
            rec = dict(observed=x-y)
            d,e = [a[t][:,0]-b[t][:,0] for t in (g,h)]
            assert len(d)==len(e)==16384
            k = len(d)//100
            low,high = np.sort(d)[k],np.sort(e)[-k-1]
            for key,t,z,threshold,tail in (("gas",g,d,low,d<low),("omitted",h,e,high,e>high)):
                assert tail.sum()==k
                weak = np.logical_or.reduce([(v[t][:,1]<100)|(v[t][:,2]>=.1) for v in (a,b)])
                event = z<rec["observed"]
                bounds = binomtest(int(event.sum()),len(z)).proportion_ci()
                rec[key] = dict(mean=z.mean(),error=z.std()/np.sqrt(len(z)),positive=np.mean(z>0),
                    below=event.mean(),interval=list(bounds),weak=weak.mean(),weak_below=(weak&event).mean(),
                    weak_size=(weak&tail).mean(),cut=threshold)
            rec.update(power_against_gas=np.mean(e<low),power_against_omission=np.mean(d>high))
            results[gas+"/"+drop] = rec
    assert len(results)==6
    out.with_name("odds.json").write_text(json.dumps(results,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Simulated changes of methane odds on the same eight spectral measurements, conditional on the observed means. No new validation.")))


if __name__=="__main__":
    run(*sys.argv[1:])
