"""Regroup the temperature trials by star after selecting on controls only."""

from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")


def selected(order):
    reg = pd.read_csv(E/"k_register.csv").drop_duplicates("filename").set_index("filename")
    a = pd.read_csv(E/f"sTemp{order}.csv").query("proposal=='drop'")
    assert a.groupby("name").temp.nunique().eq(4).all()
    d = a.loc[a.groupby("name").noise.idxmin()].copy()
    d["norm"] = np.sqrt(d.q)
    star = d.name.map(reg.star)
    assert star.notna().equals(d.name.str.endswith(".fits"))
    d["sample"] = np.select([d.name.isin(["A","B"]),star.str.startswith("SIMP",na=False),
                              star.notna()],["atlas","SIMP","CRIRES+"],"IGRINS")
    d["star"] = star.fillna(d.name).str.replace(" ","")
    return d[["target","sample","star","name","temp","controls","noise","pixels",
              "residual","bounds","scale_h2s","norm","gain"]]


if __name__=="__main__":
    a = pd.concat(map(selected,[86,90]))
    a.to_csv("sulfide_selected.csv",index=False,float_format="%.10g")
    rows = []
    for (t,group),d in a.groupby(["target","sample"]):
        stars = d.groupby("star").gain.median()
        rows.append(dict(target=t,sample=group,spectra=len(d),omit=(d.gain>0).sum(),
                         sources=len(stars),omit_by_source=(stars>0).sum(),
                         norm=d.norm.median(),limits=(d.bounds>0).sum(),
                         with_core=d.residual.notna().sum()))
    pd.DataFrame(rows).to_csv("sulfide_samples.csv",index=False,float_format="%.10g")
