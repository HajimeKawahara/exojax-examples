"""Test a methane line-list replacement at fixed abundance and after recalibration."""

import sys

import numpy as np
import pandas as pd

from ammonia import compare_fig
from model import Order
from telluric import VMR,column_templates,parameters
from trace_fit import PPM,install,site,trace


def run(name,m):
    versions = ["HITEMP","MM2024","MMfull"]
    fits = {k:pd.read_csv(f"mceg/evidence/tr{k}{m}_fits.csv").set_index("component") for k in versions}
    targets = pd.read_csv("mceg/evidence/open.csv").query("order==@m").target.tolist()
    targets += {77:[2.29393],82:[2.18466]}.get(m,[])
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    sky = {t:column_templates(t,params) for t in targets}
    bvc = np.load("data/native.npz")["bvc"]
    figures,rows,samples = [],[],[]
    for c in "AB":
        o = Order(c,m,[2.342557515])
        gas = {k:trace(o,k)["full"] for k in versions}
        nh3 = trace(o,"NH3")["full"]
        predictions = {}
        # The same fitted spectrum and position mask define both contrasts.
        for key in reversed(versions):
            x = fits[key].loc[c,[f"x{i}" for i in range(9)]].to_numpy(float)
            a,b = install(o,x,[nh3,gas[key]])
            predictions[key] = o.direct
        ppm = PPM[1]*np.exp(x[8])
        figures.append(compare_fig(o,{k:ppm*z for k,z in gas.items()},column=2))
        delta = {"omit":o.response(-b)}
        for k in versions[1:]:
            delta[k] = o.response(ppm*gas[k]-b)
            delta[k+"_refit"] = predictions[k]-o.direct
        for t in targets:
            sample,scores = site(o,t,delta,sky[t],bvc)
            samples.append(sample)
            rows.extend(scores)
    for key,items in [("fig",figures),("scores",rows),("samples",samples)]:
        pd.concat(items).to_csv(name+"_"+key+".csv",index=False,float_format="%.11g")


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
