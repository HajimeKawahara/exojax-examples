"""Evaluate the five doublets using independent L dwarf column estimates."""

import numpy as np
import pandas as pd

from blue_side import CO,E,SITE
from opacity import xs
from thermal_sequence import data,model,test


def predict():
    a = pd.read_csv(E/"blue_water.csv").query("ju>=20")
    co = pd.read_csv(E/"blue_co.csv")
    sites = pd.DataFrame(dict(target=a.site.unique()))
    for key in ("v","v0","v1"):
        sites[key] = np.where(sites.target==SITE,-25.5,0.)
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,
                            sites.target])
    stars = pd.read_csv(E/"thermal_fits.csv").query("order==76").set_index("name")
    sample = list(data(76,"seqCO"))
    for temp in sorted(stars.common.unique()):
        o,fixed,gases,edits = model(76,temp)
        b = o.bg
        hot = 4.e-4*o.units*xs(o.grid,co[co.S>=b["cutoff"]],CO,b["temp"],b["pressure"])
        y = a.assign(nu=a.w24,el=a.el+a.dl)
        old,new = o.absorption(a),o.absorption(y)
        variants = {k:("h2o",v) for k,v in dict(pairs=new-old,
                    reverse=o.absorption(a.assign(nu=2*a.nu-a.w24))-old,
                    omit=-old,bt2=o.absorption(y.assign(A=y.bt2_A))-old,
                    weak=.75*new-old,strong=1.25*new-old).items()}
        variants.update(no_r=("co",-hot),more_r=("co",9*hot),hot_strong=edits["hot_strong"])
        for label in ("HITEMP","MM"):
            g = gases.copy()
            if label=="MM":
                g["ch4"] = gases["ch4"]+edits["MM"][1]
            variants["no_ch4"] = "ch4",-g["ch4"]
            for args in sample:
                if stars.at[args[0],"common"]==temp:
                    for row in test((o,fixed,g,variants),76,temp,sites,guard,*args):
                        yield dict(methane=label,**row)


if __name__=="__main__":
    d = pd.DataFrame(predict())
    assert set(d.methane)=={"HITEMP","MM"}
    d.to_csv("blue_stars.csv",index=False,float_format="%.10g")
