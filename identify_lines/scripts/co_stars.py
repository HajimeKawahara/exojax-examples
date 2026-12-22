"""Predict the CO head responses with parameters fitted off target per star."""

import sys

import numpy as np
import pandas as pd

from co_extent import depths
from thermal_sequence import E,data,model,test

SITES = {76:[2.352295],77:[2.32248,2.32392,2.323068],78:[2.29338,2.29393]}


def fit(m):
    center = pd.DataFrame(dict(target=SITES[m]))
    for k in ("v","v0","v1"):
        center[k] = 0.
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,
                            np.concatenate(list(SITES.values()))])
    selected = pd.read_csv(E/"thermal_fits.csv").query("order==@m").set_index("name")
    sample = list(data(m,"seqCO"))
    for temp in sorted(selected.common.unique()):
        o,fixed,gases,edits = model(m,temp)
        z = dict(o.bg,units=o.units,vmr=[0.,4.e-4],co=4.e-4*o.bg["co"])
        # This baseline uses Li2015 column four for all CO transitions.
        change,audit = depths(z,[78-m],stored_positions=True)
        assert audit.radius.max()<1.
        assert min((z["co"]+v).min() for v in change.values())>=-1.e-9
        for label in ["HITEMP","MM"]:
            g = gases.copy()
            if label=="MM":
                g["ch4"] = gases["ch4"]+edits["MM"][1]
            variants = {k:("co",a) for k,a in change.items()}
            variants.update(no_ch4=("ch4",-g["ch4"]),hot_strong=edits["hot_strong"])
            for args in sample:
                name = args[0]
                if name not in selected.index or selected.at[name,"common"]!=temp:
                    continue
                for row in test((o,fixed,g,variants),m,temp,center,guard,*args):
                    yield dict(methane=label,**row)


if __name__=="__main__":
    name,m = sys.argv[1:]
    d = pd.DataFrame(fit(int(m)))
    assert d.methane.nunique()==2
    for label,q in d[d.proposal=="lab"].groupby(["target","methane"]):
        s = q[~q.name.isin(["A","B"])]
        print(label,len(s),(s.gain>0).sum(),s.gain.median(),s.q.median())
    d.to_csv(name+".csv",index=False,float_format="%.10g")
