"""Compare both CO lists on common pixels before grouping by visit."""

from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")
SOURCES = ["rrRevH","dualRevH","rrRevK76","rrRevK77","rrRevK78","esoRevK77"]
EXTRA = ["all_hot/HITEMP","near_hot/HITEMP","rev_lab/revised","o17_lab/o17"]


def summaries(name):
    d = pd.read_csv(E/(name+"_scores.csv")).query("scale==1 and central>=2").copy()
    if "frame" in d:
        d["tag"] = d.method+"_"+d.power.astype(str)
        d["civil"] = d["file"] = d.frame.astype(str)+d.component
    elif name!="dualRevH":
        d["tag"] = "visits"
    for (tag,t,cut),z in d.groupby(["tag","target","cut"]):
        b = z.pivot(index=["civil","file"],columns="proposal",
                    values=["projected","fixed","change","obs"])
        assert b.projected.notna().all().all()
        for probe in list(b.projected)+EXTRA:
            y,_,x = probe.partition("/")
            if y not in b.projected or (y=="rev_lab" and t not in (2.29338,2.29393)):
                continue
            def ref(key):
                return b[key][x] if x else 0.
            cols = {k:b[k][y]-ref(k) for k in ["projected","fixed","change"]}
            a = pd.DataFrame(dict(obs=b.obs[y]-ref("change"),**cols)).groupby(level=0).median()
            v = a.projected
            yield dict(source=name,method=tag,target=t,cut=cut,probe=probe,n=len(v),
                       profiles=len(b),wins=(v>0).sum(),q25=v.quantile(.25),q75=v.quantile(.75),
                       **a.median().to_dict())


if __name__=="__main__":
    z = pd.DataFrame(r for n in SOURCES for r in summaries(n))
    z.to_csv("co_revision.csv",index=False,float_format="%.10g")
    print(z.groupby("source").size())
