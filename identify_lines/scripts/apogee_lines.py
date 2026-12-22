"""Screen DR17 Turbospectrum transitions in the two H-band residuals."""

from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.constants import physical_constants

from inventory import C, COLUMN, budget

D = Path("data/apogee")
E = Path("mceg/evidence")
SPECIES = {"0607":"CN","0608":"CO","0108":"OH","0606":"C2","0126":"FeH"}
PF = {"CN":"exomol/12C-14N__KTPSYT","C2":"hr/12C2__8states","OH":"exomol/16O-1H__MYTHOS"}
RE = 100.*physical_constants["classical electron radius"][0]
KB = physical_constants["Boltzmann constant in eV/K"][0]


def read(kind):
    path = D/("turbospec.20180901t20."+kind)
    checks = {f:h for h,f in map(str.split,(D/"turbospec.sha1sum").read_text().splitlines())}
    with path.open("rb") as b:
        assert file_digest(b,"sha1").hexdigest()==checks[path.name]
    with path.open() as f:
        for header in f:
            _,code,tail = header.split("'")
            label = " ".join(next(f).strip(" '\n").split())
            key = code.strip().split(".")[0]
            gas = SPECIES[key] if kind=="molec" else label.split()[0].title()
            for _ in range(int(tail.split()[-1])):
                air,energy,gf = map(float,next(f).split()[:3])
                yield kind,code.strip(),label,gas,air,energy,gf


def catalog():
    frames = []
    for kind,n in [("atoms",50373),("molec",49111)]:
        a = pd.DataFrame(read(kind),columns="kind code label gas air eV loggf".split())
        assert len(a)==n
        a["um"] = a.air*1.0002732e-4
        for t in (1.51877,1.62739):
            v = C*np.log(a.um/t)
            frames.append(a.assign(target=t,v=v)[abs(v)<40.])
    d = pd.concat(frames,ignore_index=True)
    # Calibrate the fixed air conversion against all three overlapping Li lines.
    triplet = pd.read_csv(E/"co_triplet_lines.csv").query("member==0")
    co = d[(d.target==1.62739)&(d.code=="0608.012016")]
    for r in triplet.itertuples():
        assert ((abs(co.v-r.v)<.07)&(abs(co.eV-r.el/8065.54)<.001)).sum()==1
    return d


def bound(d):
    chem = pd.read_csv(E/"gas_abundances.csv")
    assert chem.loc[chem.bar.between(.03,10.),"T"].max()<2000
    for (t,k,gas),g in d.groupby(["target","kind","gas"]):
        # Use all the atoms for each ion and isotope, the largest VMR over
        # both profiles, and Q=1. Ignore saturation and stimulated emission.
        # This gives a conservative integrated optical depth for listed lines.
        vmr,_,_,rain = budget(gas,chem) if gas!="Tc" else (np.nan,)*4
        s = np.pi*RE*10**g.loggf*np.exp(-g.eV/(KB*2000.))
        width = (C*s*g.um/1.e4).sum()*10.*COLUMN
        q = 1.
        if gas in PF:
            temp,part = np.loadtxt("data/"+PF[gas]+".pf",unpack=True,usecols=(0,1))
            q = np.interp(2000.,temp,part)
        yield dict(target=t,kind=k,gas=gas,n=len(g),nearest=g.v.loc[g.v.abs().idxmin()],
                   dominant=g.v.loc[s.idxmax()],max_vmr=vmr,rainout=rain,budget_kms=vmr*width,
                   rainout_kms=rain*width,Q2000=q,scale_kms=rain*width/q)


if __name__=="__main__":
    lines = catalog()
    lines.to_csv("apogee_lines.csv",index=False,float_format="%.10g")
    table = pd.DataFrame(bound(lines))
    table.to_csv("apogee_limits.csv",index=False,float_format="%.10g")
    print(table.groupby(["target","kind"]).n.sum())
    print(table[table.kind=="molec"].round(6).to_string(index=False))
