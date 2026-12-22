"""Predict the candidate water and CO corrections across the L sequence."""

import sys

import numpy as np
import pandas as pd

from catalog import BASE, CO, carbon_monoxide
from opacity import xs
from thermal_sequence import E, data, model, opacity, test


def compare(m):
    sites = pd.read_csv(E/"branch_open.csv").query("order==@m").copy()
    for k in ("v","v0","v1"):
        sites[k] = sites.offset
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    ref = "condBranch" if m<79 else "warmBranch"
    a = pd.read_csv(E/(ref+"_lines.csv")).query("order==@m")
    filt = pd.read_csv(E/"thermal_fits.csv").query("order==@m").set_index("name")
    sample = list(data(m,"seqCO" if m<79 else "seqK"))
    for t in sorted(filt.common.unique()):
        o,fixed,gases,edits = model(m,t)
        if m==79:
            gases["co"] = 4.e-4*(o.bg["co"]+opacity(o,"13C-16O")/74.)
            fixed = o.bg["cia"]
        def depth(d,width,gas=BASE):
            return o.units*xs(o.grid,d,gas,o.bg["temp"],o.bg["pressure"]*width)
        variants = dict(bulk=("h2o",-.1*gases["h2o"]),co_column=("co",-.1*gases["co"]))
        for k,d in [("",a[a.peak]),("all_",a)]:
            f, = d.width.unique()
            s, = d.strength.unique()
            base = 5.e-4*depth(d,1.)
            assert (gases["h2o"]-base).min()>-1.e-8
            variants[k+"weaken"] = "h2o",(s-1.)*base
            variants[k+"sharpen"] = "h2o",5.e-4*depth(d,f)-base
            if not k:
                variants.update(omit=("h2o",-base),reverse=("h2o",(1.-s)*base))
        if m==77:
            co = carbon_monoxide()
            d = co[co.nu.isin(sites.co_nu)]
            assert len(d)==2
            base = 4.e-4*depth(d,1.,CO)
            assert (gases["co"]-base).min()>-1.e-8
            variants.update(co_weak=("co",-.1*base),co_sharp=("co",4.e-4*depth(d,.8,CO)-base))
        for label in ["HITEMP","MM"]:
            g = gases.copy()
            if label=="MM":
                g["ch4"] = gases["ch4"]+edits["MM"][1]
            variants["no_ch4"] = "ch4",-g["ch4"]
            for args in sample:
                if filt.at[args[0],"common"]==t:
                    for r in test((o,fixed,g,variants),m,t,sites,guard,*args):
                        yield dict(methane=label,**r)


if __name__=="__main__":
    name,m = sys.argv[1:]
    d = pd.DataFrame(compare(int(m)))
    assert d.methane.nunique()==2
    d.to_csv(name+".csv",index=False,float_format="%.10g")
