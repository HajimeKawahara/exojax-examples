"""Reserve old CRIRES pairs using time and seeing alone."""

import numpy as np
import pandas as pd


if __name__=="__main__":
    d = pd.read_csv("mceg/evidence/classic_science.csv")
    eligible = d[~d["sample"]].groupby(["visit","pair"]).agg(
        n=("dp_id","size"),time=("mjd_obs","min"),seeing=("tel_ambi_fwhm_start","max"))
    eligible = eligible.query("n==2 and seeing>0").reset_index().sort_values("time")
    rows = []
    for day,g in eligible.groupby("visit"):
        for j,idx in enumerate(np.array_split(g.index,min(4,len(g)))):
            row = g.loc[idx].sort_values(["seeing","time"]).iloc[0]
            rows.append(dict(**row.to_dict(),part=j))
    sel = pd.DataFrame(rows)
    sample = d[d.pair.isin(sel.pair)].merge(sel[["pair","part"]],on="pair",validate="m:1")
    assert not sample["sample"].any() and len(sample)==2*len(sel)
    sample.to_csv("classic_reserve.csv",index=False)
    print(len(sample),sample.visit.nunique(),sel.seeing.median())
