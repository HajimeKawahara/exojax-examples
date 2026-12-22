"""Put other available hot line lists on the inventory strength scale."""

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from absorbers import GASES
from blends import ISOTOPES, carbon
from catalog import partition, strengths
from exojax.database.core.line_strength import line_strength_numpy
from exojax.database.hargreaves.api import MdbHargreaves
from hitran_lines import DTYPE, records, strength
from inventory import HIGH, LOW, TEMPS, inventory


def hitran(name,mass,d,source="HITRAN2024"):
    # Intensities include terrestrial isotope fractions in these line lists.
    d = d[d.wav.between(LOW,HIGH)].copy()
    for t in TEMPS:
        if name in ("O3","NO2"):
            # TIPS 2021 ends at 1000 K for both. Use one table over all temperatures.
            from hapi import partitionSum
            q = np.empty(len(d))
            for i,idx in d.groupby("iso").indices.items():
                m = {"O3":3,"NO2":10}[name]
                q[idx] = partitionSum(m,i,float(t),version=2017)/partitionSum(m,i,296.,version=2017)
            d[f"S{t}"] = line_strength_numpy(t,d["int"].values,d.wav.values,d.El.values,q)
        else:
            d[f"S{t}"] = strength(d,float(t))
    return name,"mixed",source,mass,d.rename(columns={"wav":"nu","El":"el"})


def sources():
    d = records(np.fromfile("data/candidates.par",dtype=DTYPE))
    for k,(name,mass,_) in GASES.items():
        yield hitran(name,mass,d[d.id==k])
    for name,mass in [("CO",28),("CO2",44),("N2O",44),("O2",32),("O3",48),("CH4",16)]:
        raw = np.fromfile(f"data/hitran/{name}.par",dtype=DTYPE)
        # Use the first three isotopologues as in the Earth model.
        yield hitran(name,mass,records(raw[np.isin(raw["iso"],[b"1",b"2",b"3"])]))
    for iso,mass in {"12C-16O":28.,**ISOTOPES}.items():
        d = carbon(iso).rename(columns={"wav":"nu"})
        pf = partition("data/"+iso+"__Li2015")
        d = d[d.nu.between(LOW,HIGH)].copy()
        for t in TEMPS:
            d[f"S{t}"] = strengths(t,d.A.values,d.g.values,d.nu.values,d.el.values,pf)
        yield "CO",iso,"Li2015",mass,d
    fe = MdbHargreaves("data/FeH/Hargreaves2010",nurange=[LOW,HIGH]).df
    pf = partition("data/56Fe-1H__MoLLIST")
    for t in TEMPS:
        q = np.interp([296,t],*pf)
        fe[f"S{t}"] = line_strength_numpy(t,fe.Sij0.values,fe.nu_lines.values,fe.elower.values,q[1]/q[0])
    yield "FeH","56Fe-1H","Hargreaves2010",57.,fe.rename(columns={
        "nu_lines":"nu","elower":"el","jlower":"jl","jupper":"ju"})
    methane = pd.DataFrame(dict(np.load("data/methane.npz")))
    yield hitran("CH4",16,methane,"HITEMP2020")


def extra(ids):
    from hapi import ISO
    def read(stem,suffix):
        header = Path("data/headers/"+stem+suffix).read_text()
        declared = int(re.findall(r"Content-Length: (\d+)",header)[-1])
        raw = Path("data/"+stem+".par").read_bytes()
        assert len(raw)%161==0 and declared in (len(raw),len(raw)//161*162)
        a = np.frombuffer(raw,dtype="S161")
        assert (a.view("S1").reshape(-1,161)[:,-1]==b"\n").all()
        return a
    # The service counted two bytes for line endings and returned LF only.
    # Verify every record against a second set of smaller queries.
    together = read("extra",".par.http")
    pieces = np.concatenate([read("hits"+str(i),".http") for i in range(3)])
    np.testing.assert_array_equal(np.sort(together),np.sort(pieces))
    d = records(together.view(DTYPE))
    assert d.wav.between(LOW,HIGH).all()
    keys = {k for k,v in ISO.items() if v[0] in ids}
    assert len(keys)==len(ids) and set(zip(d.id,d.iso))<=keys
    for m in sorted(set(k[0] for k in keys)):
        info = ISO[m,1]
        name = "NO+" if m==36 else info[-1]
        yield hitran(name,info[3],d[d.id==m])


if __name__=="__main__":
    if len(sys.argv)==1:
        inventory("hotLines",sources())
    else:
        inventory("extraHits",extra(set(map(int,sys.argv[1:]))))
