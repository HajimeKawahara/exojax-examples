"""Vary unassigned FeH lower energies at fixed laboratory temperature and strength."""

import sys

import numpy as np
import pandas as pd
from exojax.utils.constants import hcperk

from feh_column import E,TARGET,column,iron_groups,sample,test


def calculate(parent,catalog,thermal):
    d = pd.read_csv("data/FeH_Hargreaves2010.csv",comment="#")
    assigned = d.loc[d.j_lower.notna(),"e_lower"]
    single,local,_ = iron_groups()
    region = d[local(d.wavenumber)]
    assert len(region)==4 and single(region.wavenumber).sum()==1
    assert region.j_lower.isna().all() and region.e_lower.eq(2250.).all()
    lo,hi = assigned.min(),assigned.max()
    bank = column(catalog,*map(float,thermal))
    o,_,_,cuts,_ = bank
    t = o.bg["temp"][:,None]
    # At fixed S(2200 K) all other factors cancel. The envelope allows
    # different energies above and below 2200 K and is deliberately optimistic.
    factor = lambda e: np.expm1(hcperk*(2250.-e)*(1./t-1./2200.))
    for q,key in (("line","omit_line"),("local","no_local")):
        dt = -cuts[key]
        for k,e in [("low",lo),("high",hi),("zero",0.),("max",np.where(t<=2200.,0.,hi))]:
            cuts[q+"_"+k] = np.maximum(0.,dt)*factor(e)
    rows,samples = [],[]
    for args in sample():
        test(bank,*args,rows,samples)
    r = pd.DataFrame(rows).query("target==@TARGET")
    original = pd.read_csv(E/(parent+"_scores.csv")).query("target==@TARGET")
    ref = r[r.proposal.isin(original.proposal)]
    assert list(zip(ref.name,ref.proposal))==list(zip(original.name,original.proposal))
    np.testing.assert_allclose(ref[["core","change","projected"]],original[["core","change","projected"]],
                               rtol=1.e-5,atol=1.e-7)
    return r[~r.proposal.isin(original.proposal)].assign(model=parent,low=lo,high=hi)


if __name__=="__main__":
    name,parent,catalog,*thermal = sys.argv[1:]
    scores = calculate(parent,catalog,thermal)
    assert len(scores)==8*scores.name.nunique()
    scores.to_csv(name+".csv",index=False,float_format="%.10g")
