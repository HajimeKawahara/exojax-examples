"""Use the same exclusion and blend modes as the 351571 experiment."""

import sys

from catalog import water
import companion_source as source


if __name__=="__main__":
    name,order,gas = sys.argv[1:]
    m = int(order)
    b,l = {72:(40,245913),77:(43,245909),86:(48,295303),101:(56,245893)}[m]
    d = water(b,1.e-26).query("u==276896 and l==@l").copy()
    assert len(d)==1
    d["center"] = 1.e4/(d.nu-d.dl-.07)
    d["prediction"] = 1.e4/(d.nu-d.dl-.14)
    d.to_csv(name+"_sites.csv",index=False,float_format="%.13g")
    source.LEVEL = 276896
    source.SHIFTS = dict(unchanged=0.,proposal=-.14,reverse=.14,short=-.08,long=-.20)
    source.make(name,m,gas,None if m==72 else "NHfull",
                lambda o,r,parts:source.test(o,d,parts),holdout=d.center.to_numpy())
