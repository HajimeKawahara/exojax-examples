"""Transfer relative H2S and methane responses to the Tannock T6 spectra."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from blends import opacity
from mm_opacity import weak
from opacity import background
from sulfide_profiles import responses, SITES
from sulfur import depth
from t6_source import Column,calibrate,compare,source,train
from trace_opacity import absorption,read


def full(o,gas):
    lo,hi = (o.grid[0]-9.)//100,(o.grid[-1]+9.)//100
    bins,table,_ = weak(range(int(lo),int(hi)+1),gas)
    return 1.e-6*(absorption(o,gas,read(gas,o.grid))+absorption(o,gas,bins,table=table))


def changes(o,row,sulfur,other,levels=None):
    z = o.bg
    p = np.log(z["pressure"])
    temp = np.interp(p,np.linspace(p[0],p[-1],7),[row[f"T{i}"] for i in range(7)])
    ch4 = row["methane"]*z["ch4"]
    nh3 = row["ammonia"]*z["current"]
    tau = z["cia"]+row["water"]*1.e-6*z["h2o"]+3.e-4*z["co"]+ch4+nh3
    def emit(x):
        assert x.min()>-1.e-8
        return np.asarray(o.art.run(np.maximum(x,0.),temp))
    base = emit(tau)
    o.response = lambda d: emit(tau+d)/base-1.
    if levels is None:
        out = responses(o,dict(h2s=25.,ch4=row["methane"]),[sulfur,ch4],False,o.m==110)
    else:
        from opacity import water_lines
        o.p = [np.log(row["water"]/500.)]
        o.lines = water_lines(o.grid,z["cutoff"],z["wings"])
        out = {"water":o.level_response(levels)}
    out.update(no_h2s=o.response(-sulfur),half_nh3=o.response(-.5*nh3),
               less_ch4=o.response(-.1*ch4))
    if other is not None:
        switch = row["methane"]*other-ch4
        out["MM"] = o.response(switch)
        if levels is not None:
            o.response = lambda d: emit(tau+switch+d)/base-1.
            out["joint"] = o.level_response(levels)
    return out


def run(name,m,use_mm,pair=False):
    z = background(m,"A",1050.)
    o = Column(z)
    o.m = m
    z["ch4"] = 1.e-6*opacity(o,"CH4")
    z["current"] = full(o,"NH3")
    sulfur = 25.*depth(o,None)
    z["cia"] = z["cia"]+sulfur
    other = full(o,"CH4") if use_mm else None
    model = source(o)
    levels = None
    if pair:
        from narrow import E,variants
        sites = {102:[1.75665],110:[1.62739,1.6340953]}[m]
        net = pd.read_csv(E/"network.csv",index_col="level")
        prior = pd.read_csv(E/"spin_prior.csv")
        levels = {}
        for t in sites:
            levels.update(variants(t,net,prior)["proposal"])
    else:
        sites = SITES[m]
    centers = np.r_[pd.read_csv("table4.csv").rest_um,sites]
    records,tests,profiles = [],[],[]
    with ZipFile("data/tannock.zip") as archive:
        file, = [f for f in archive.namelist() if f.endswith(f"order_{m:03}.txt")]
        data = np.loadtxt(archive.open(file),delimiter=",",unpack=True)
        for t in (1000,1100):
            b = np.loadtxt(archive.open(f"Bobcat_Alternate_A_Model_teff{t}logg5.txt"))[::-1].T
            fit = calibrate(data,b,centers)
            row,_ = train(o,t,b,centers,"current",model)
            records.append(dict(**row,obs_controls=fit[5]["controls"],rv=fit[5]["rv"],
                                spin=fit[5]["rotation"],scatter=fit[5]["scatter"]))
            print(records[-1],flush=True)
            for label,change in changes(o,row,sulfur,other,levels).items():
                for site in sites:
                    key = dict(order=m,teff=t,target=site,proposal=label)
                    stat,samples = compare(o,site,data,fit,change)
                    tests.append(dict(**key,**stat))
                    if samples is not None:
                        profiles.append(samples.assign(**key))
    for tag,d in [("fits",pd.DataFrame(records)),("scores",pd.DataFrame(tests)),
                  ("profiles",pd.concat(profiles))]:
        d.to_csv(name+"_"+tag+".csv",index=False,float_format="%.11g")


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),"--mm" in sys.argv,"--water" in sys.argv)
