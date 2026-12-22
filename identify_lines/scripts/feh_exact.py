"""Check energy changes before MODIT, including opposite shifts within the blend."""

import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

from feh_column import E,TARGET,column,iron_groups,sample,test
from hydrides import iron,line_strength_numpy


def direct(parent,catalog,thermal):
    bank = column(catalog,*map(float,thermal))
    o,_,gases,cuts,_ = bank
    single,local,_ = iron_groups()
    ref = pd.read_csv(E/("energy"+parent[3:]+".csv"))
    hi = ref.high.iloc[0]
    # Re-refer each laboratory line to 2200 K before replacing its energy.
    def strength(t,s,nu,e,qr):
        assert local(nu).sum()==4 and single(nu).sum()==1
        lab = line_strength_numpy(2200.,s,nu,e,1.)
        new = np.where(single(nu),center,np.where(local(nu),blue,e))
        return line_strength_numpy(t,lab,nu,new,qr,Tref=2200.)
    for name,center,blue in [("line_zero",0.,2250.),("local_zero",0.,0.),
                             ("local_high",hi,hi),("split",0.,hi)]:
        with patch("hydrides.line_strength_numpy",strength):
            cuts[name] = .001*iron(o)-gases[1]
    rows,samples = [],[]
    for args in sample():
        test(bank,*args,rows,samples)
    d = pd.DataFrame(rows).query("target==@TARGET and proposal in ['line_zero','local_zero','local_high','split']")
    ref = ref[["name","proposal","change","projected"]].rename(columns={"change":"approx","projected":"approx_proj"})
    d = d.merge(ref,how="left",validate="1:1")
    assert d.approx.notna().sum()==3*d.name.nunique()
    return d.assign(model=parent)


if __name__=="__main__":
    name,parent,catalog,*thermal = sys.argv[1:]
    d = direct(parent,catalog,thermal)
    print((d.change-d.approx).abs().max(),(d.projected-d.approx_proj).abs().max())
    d.to_csv(name+".csv",index=False,float_format="%.10g")
