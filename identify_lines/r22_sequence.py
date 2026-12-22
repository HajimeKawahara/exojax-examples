"""Predict the high-J change in the comparison stars using off-site temperatures."""

import numpy as np
import pandas as pd

from r22 import E,SITE,edits
from thermal_sequence import data,model,test


def scores():
    sample = list(data(77,"seqCO"))
    temperatures = pd.read_csv(E/"thermal_fits.csv").query("order==77").set_index("name")
    targets = pd.DataFrame(dict(target=[SITE],v=-12.45,v0=-12.45,v1=-12.45))
    guards = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    for temp in sorted(temperatures.common.unique()):
        o,fixed,gases,changes = model(77,temp)
        variants = {k:("h2o",v) for k,v in edits(o.absorption).items()}
        variants.update(hot_half=changes["hot_half"],co_column=("co",-.1*gases["co"]))
        for source in ("MM","HITEMP"):
            g = gases.copy()
            if source=="MM":
                g["ch4"] = g["ch4"]+changes["MM"][1]
            variants["no_ch4"] = "ch4",-g["ch4"]
            for args in sample:
                if temperatures.at[args[0],"common"]==temp:
                    for row in test((o,fixed,g,variants),77,temp,targets,guards,*args):
                        yield dict(source=source,**row)


if __name__=="__main__":
    d = pd.DataFrame(scores())
    assert d.source.nunique()==2
    d.to_csv("r22_sequence.csv",index=False,float_format="%.10g")
