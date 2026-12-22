"""Match the 2025 irregular CO dipole calculation to the working Li2015 lines."""

from io import BytesIO
from subprocess import check_output
from zipfile import ZipFile

import numpy as np
import pandas as pd

from catalog import CO,C,partition,strengths


def read():
    with ZipFile("data/S0022285225000530-mmc1.zip") as z:
        stream = z.read("Supplementary_material.rar")
    content = check_output(["bsdtar","-xOf","-","Irreg26_Fit2a.dat"],input=stream)
    d = pd.DataFrame(np.loadtxt(BytesIO(content),skiprows=19),
                     columns="vu ju vl jl m energy position moment rate s296".split())
    assert len(d)==159325 and np.all(d.m==np.where(d.ju>d.jl,d.ju,-d.jl))
    return d


def match():
    new = read()
    index,e,g,j,v = np.loadtxt(CO+".states.bz2",usecols=range(5),unpack=True)
    np.testing.assert_array_equal(index,np.arange(1,len(index)+1))
    u,l,a,w = np.loadtxt(CO+".trans.bz2",unpack=True)
    u,l = u.astype(int)-1,l.astype(int)-1
    nu = e[u]-e[l]
    s = strengths(1500.,a,g[u],nu,e[l],partition(CO))
    old = pd.DataFrame(dict(u=u+1,l=l+1,vu=v[u],ju=j[u],vl=v[l],jl=j[l],A=a,
                            nu=nu,el=e[l],g=g[u],S=s,stored=w))
    old = old[old.nu.between(3850.,6900.)&(old.S>=1.e-26)]
    keys = ["vu","ju","vl","jl"]
    z = old.merge(new,how="left",on=keys,validate="1:1")
    assert z.notna().all().all() and (z.g==2*z.ju+1).all()
    for k in keys+["m"]:
        z[k] = z[k].astype(int)
    # Keep the same partition sum for both lists. Verify units at 296 K.
    calc = strengths(296.,z.rate,z.g,z.position,z.energy,partition(CO))
    z["check"] = calc/z.s296
    np.testing.assert_allclose(z.check,1.,rtol=3.e-4,atol=0.)
    z["ratio"] = z.rate/z.A
    z["dv"] = C*np.log(z.nu/z.position)
    z["um"] = 1.e4/z.nu
    return z


if __name__=="__main__":
    z = match()
    z.to_csv("co_update.csv",index=False,float_format="%.14g")
    print(len(z),abs(z.check-1.).max())
    print(z.groupby(z.vu-z.vl)[["ratio","dv"]].agg(["min","median","max"]))
    print(z[(abs(z.um-1.62739)<.0001)|(abs(z.um-2.29338)<.0001)]
          [["vu","vl","m","um","ratio","dv"]])
