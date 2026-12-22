"""Recheck non-water transfers under isotope and abundance assumptions."""

import re
from pathlib import Path
import numpy as np
import pandas as pd
from nonwater import FIT_TABLES

E = Path("mceg/evidence")
KNOWN = ["CO","CH4","NH3","H2","H2S","FeH"]
KEY = ["region","order","target","flag_B","library","gas","source","iso","temp"]


def fraction(name,iso,abund):
    if iso in ("atom","mixed"):
        return 1.
    atoms = iso.split("_")[0].split("-")
    product = 1.
    for a in atoms:
        term,n = re.fullmatch(r"(\d+[A-Za-z]+)(\d*)",a).groups()
        if term in ("26Al","93Zr"):
            return 0.  # absent in this terrestrial mixture
        product *= abund[term]**int(n or 1)
    if name in ("C3","CO2") and len(atoms)==3 and atoms[0]!=atoms[-1]:
        product *= 2
    if name=="H3+" and len(atoms)>1:
        product *= 3
    if name=="H2+" and iso=="1H-2H_p":
        product *= 2
    return product


def evaluate():
    table = pd.read_csv("data/iso_mn.txt",comment="#")
    abund = table.set_index("isotope").abundance/100.
    targets = pd.read_csv(E/"open.csv")
    d = pd.concat([pd.read_csv(E/(source+".csv")) for source in FIT_TABLES])
    d = d.merge(targets[["order","target","region","flag_B"]],on=["order","target"],validate="m:1")
    names = d[["gas","iso"]].drop_duplicates()
    names["mix"] = [fraction(r.gas,r.iso,abund) for r in names.itertuples()]
    assert names.mix.between(0.,1.).all()
    d = d.merge(names,on=["gas","iso"],validate="m:1")
    a = d.other_fraction.where(d.gas.isin(KNOWN),d.other_fraction.clip(lower=0.))
    d["inferred_ppm"] = 1.e6*a*d.cap
    d["available_ppm"] = 1.e6*d.mix*d.rainout
    for label,limit in [("isotope",d.mix),("chem",d.mix*d.rainout/d.cap),
                        ("tenfold",d.mix*(10.*d.rainout/d.cap).clip(upper=1.))]:
        b = np.sign(a)*np.minimum(abs(a),limit)
        d[label] = b*(2*d.h-b*d.q)
    np.testing.assert_allclose(a*(2*d.h-a*d.q),d.other_gain,rtol=1.e-6,atol=1.e-6)
    z = d.pivot(index=KEY,columns="component",
                values=["other_gain","isotope","chem","tenfold","inferred_ppm","available_ppm"])
    z.columns = [k+"_"+c for k,c in z.columns]
    z = z.reset_index()
    for k in ["other_gain","isotope","chem","tenfold"]:
        x,y = z[k+"_A"],z[k+"_B"]
        z[k] = np.where(z.flag_B=="N",x,np.minimum(x,y))
    return z


if __name__=="__main__":
    z = evaluate()
    assert z.region.nunique()==18 and len(z)==165*3*18
    z.to_csv("expanded_isotopes.csv",index=False,float_format="%.9g")
    rows = []
    for k in ["other_gain","isotope","chem","tenfold"]:
        q = z.dropna(subset=[k])
        best = q.loc[q.groupby("region")[k].idxmax()]
        rows.append(best.assign(test=k,value=best[k]))
        print(k,best.loc[best[k].idxmax(),["target","gas","iso",k]].to_dict())
    pd.concat(rows).sort_values(["region","test"]).to_csv("expanded_best.csv",index=False,float_format="%.9g")
