"""Compare the umbral water responses with lines outside the target list."""

from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")
BLOCKS = (42,43,44,45,46,48,50,51,55,56,57,61,65)


def read(key):
    tags = [("spotEdge" if b in (51,55) else "umbra")+str(b) for b in BLOCKS]
    return pd.concat([pd.read_csv(E/f"{k}_{key}.csv") for k in tags],ignore_index=True)


def review():
    targets = read("targets").drop_duplicates(["region","u","l"])
    open_sites = pd.read_csv(E/"open.csv")
    assert set(open_sites.region)<=set(targets.region)
    targets["initially_open"] = targets.region.isin(open_sites.region)
    rows = read("tests")
    # Aggregate the three temperatures and two saturation laws on the
    # same pixels before counting transitions or estimating dispersion.
    keys = ["spectrum","region","u","l"]
    d = rows.groupby(keys).agg(fits=("scale","size"),scale=("scale","median"),
          minimum=("scale","min"),maximum=("scale","max"),q=("q","median"),
          fraction=("fraction","median"),remove=("remove","median")).reset_index()
    d["selected"] = (d.fits==6)&(d.fraction>.4)&(d.q>.01)
    a = targets.merge(pd.DataFrame({"spectrum":[1,4]}),how="cross").merge(
        d,on=keys,how="left",validate="one_to_one")
    for i in [1,4]:
        controls = d[(d.spectrum==i)&(d.region==0)&d.selected]
        assert len(controls)>100
        x = np.sort(controls.scale)
        use = (a.spectrum==i)&(a.selected==True)
        a.loc[use,"controls"] = len(x)
        a.loc[use,"rank"] = np.searchsorted(x,a.loc[use,"scale"])/len(x)
        print(i,len(controls),np.quantile(x,[.16,.50,.84]))
    return a


if __name__=="__main__":
    a = review()
    a.to_csv("spot_review.csv",index=False,float_format="%.10g")
    print(a.groupby(["spectrum","initially_open"]).agg(
        sites=("region","nunique"),covered=("fits","count"),compared=("rank","count")))
    print(a[a.initially_open&a["rank"].notna()].nsmallest(4,"rank")[
          ["spectrum","u","l","region","scale","rank"]].to_string(index=False))
