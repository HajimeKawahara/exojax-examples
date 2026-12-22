"""Check the spatial and velocity separations against the published orbit."""

import numpy as np
import pandas as pd

from crires_sites import E,coefficients
from rr_orbit import orbit


def audit(label,source,fit):
    d = pd.read_csv(E/(source+".csv"))
    a = coefficients(pd.read_csv(E/(fit+".csv")))
    rows = d.merge(a[["candidate","match","rv","R","wave_err","mad"]],on="key",validate="1:1")
    t = pd.read_csv(E/"classic_science.csv",index_col="dp_id")
    z = rows.groupby(["visit","pair","nod","file"]).median(numeric_only=True)
    velocity = rows.groupby(["visit","pair","nod","file","candidate"]).rv.median().unstack()
    for (visit,pair,nod,file),v in z.iterrows():
        jd = float(t.at[file,"mjd_obs"])+2400000.5+150./86400.
        east,north,dv = orbit(jd)
        pa = np.deg2rad(v.angle)
        along = abs(east*np.sin(pa)+north*np.cos(pa))
        across = abs(east*np.cos(pa)-north*np.sin(pa))
        vel = velocity.loc[(visit,pair,nod,file)]
        yield dict(sample=label,visit=visit,pair=pair,nod=nod,file=file,R=v.R,mad=v.mad,
                   expected=along,measured=.086*v.separation,across=across,
                   speed=dv,split=vel.A-vel.B,rvA=vel.A,rvB=vel.B,wave_error=v.wave_err)


if __name__=="__main__":
    log = pd.DataFrame([*audit("pilot","classicSlope","slopeFit"),
                        *audit("reserve","reserveSlope","resFit")])
    log.to_csv("classic_orbit.csv",index=False,float_format="%.9g")
    d = log.groupby("visit").median(numeric_only=True)
    print(d[["expected","measured","across","speed","split"]].round(3))
    print((d.expected-d.measured).abs().max(),(d.speed-d.split).abs().max())
