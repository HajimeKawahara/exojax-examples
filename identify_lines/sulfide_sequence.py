"""Check the temperature dependence of both H2S groups on masked spectra."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from dwarfs import spectra
from k_sulfide import SITES,groups
from rr_science import C,atmosphere,sampler
from thermal_sequence import E,SLOPE,data,model,test


def crires(m,cut):
    sky = {}
    for tag,how in [("kCompare","control"),("kFast","literature")]:
        a = pd.read_csv(E/f"{tag}{m}_fits.csv").query("registration==@how and atmosphere=='A'")
        for r in a.itertuples():
            _,x,y,e,_ = next(d for d in spectra(Path("data")/r.filename) if d[0]==r.chip)
            key = (r.chip,round(x[0]/100))
            if key not in sky:
                sky[key] = atmosphere(x[0]-120.,x[-1]+120.)
            u,z = sky[key]
            tau = np.array([r.water,r.ch4,r.co2,r.dry])@z
            t = sampler(x,u,r.power)(np.exp(-np.interp(u-r.sky,u,tau)))
            good = np.isfinite(y+e)&(t>=cut)&(e>0)&(y>4*e)
            # Keep both detector pixels of a pair or neither. This still
            # samples a resolution element at R=86000 about twice.
            def pair(v):
                return v.reshape(-1,2).mean(axis=1)
            values = pair(y/t.clip(.01))
            yield r.filename,pair(x)-r.start,values,pair(good)==1.,r.spin,C/r.power,0


def variants(m,temp):
    o,fixed,gases,edits = model(m,temp)
    b = o.bg
    full,drop,lines,water = groups(m,o.grid,b["temp"],b["pressure"],o.units,5.e-4,20.e-6)
    np.testing.assert_allclose(full,gases["h2s"],atol=1.e-11)
    edits.update(drop=("h2s",drop),twice=("h2s",-drop),water=("h2o",water),
                 reverse=("h2o",-water),strong=("h2o",.1*lines[-1]),weak=("h2o",-.1*lines[-1]))
    return o,fixed,gases,edits


if __name__=="__main__":
    name,order,cut,*temps = sys.argv[1:]
    m = int(order)
    # Stay inside the methane partition table even at 40 bar.
    SLOPE[2100] = .045
    windows = pd.DataFrame(dict(target=SITES[m],v=0.,v0=0.,v1=0.))
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    ref = "seqBlue" if m==90 else "seqWater"
    sample = list(data(m,ref))+list(crires(m,float(cut)))
    rows = []
    for t in map(int,temps):
        bank = variants(m,t)
        for args in sample:
            rows.extend(test(bank,m,t,windows,guard,*args))
    df = pd.DataFrame(rows)
    assert set(df.proposal)>={"drop","water"}
    df.to_csv(name+".csv",index=False,float_format="%.10g")
    print(df.groupby("temp").name.nunique().to_dict())
