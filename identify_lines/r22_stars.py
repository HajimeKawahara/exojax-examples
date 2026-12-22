"""Transfer one frequency difference to the remaining K-band water lines."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import BASE,C,water
from opacity import xs
from r22_links import FAMILY
from stellar import GRID,VMR,compare,cross_sections,parameters,sky,sky_offset,spectra

E = Path("mceg/evidence")


def sites():
    d = pd.read_csv(E/"r22_lines.csv")
    return d.query("block>=42 and n>=2 and err<.01 and step==1 and hot>1.e-24")


def bank(row,t,p,background):
    d = water(row.block,1.e-26)
    a = d[(d.u==row.u)&(d.l==row.l)]
    assert len(a)==1
    wave = 1.e4/row.nu
    old,co,_ = cross_sections(wave,a,t,p,background,variants={})
    x = row.nu*np.exp(-GRID[::-1]/C)
    def calc(frequency):
        return 1.e22*xs(x,a.assign(nu=frequency),BASE,np.array([t]),np.array([p]))[0,::-1]
    base = old-calc(row.nu)
    assert base.min()>-1.e-10
    options = dict(original=old,network=base+calc(row.reference),proposal=base+calc(row.proposed))
    options.update({f"{k/100:.2f}":base+calc(row.reference+k/100.) for k in range(-16,33)})
    return base,co,options


def test(name,temp,pressure,background):
    stars = pd.read_csv(E/"kDwarfs.csv").query(
        "water_contrast>4 and abs(odd-water)<=2 and abs(even-water)<=2")
    sample = [(r,list(spectra(Path("data")/r.filename))) for r in stars.itertuples()]
    zones = sites()
    assert set(zones.u)==set(FAMILY)
    guards = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,
                             pd.read_csv("anchors.csv").target,1.e4/zones.nu])
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    out = [],[],[]
    for row in zones.itertuples():
        wave = 1.e4/row.nu
        models = bank(row,temp,pressure,background)
        earth = {}
        for star,segments in sample:
            for s in segments:
                if s[1][0]<C*np.log(wave)+star.rv<s[1][-1]:
                    k = sky_offset(star.filename,star.rv)
                    if k not in earth:
                        earth[k] = sky(wave,params,k)
                    compare(star,s,wave,models,earth[k],guards,out,k)
        print(row.u,len(out[0]),flush=True)
    for tag,d in zip(("fits","scores","samples"),(pd.DataFrame(out[0]),pd.DataFrame(out[1]),pd.concat(out[2]))):
        d["u"] = d.target.map(dict(zip(1.e4/zones.nu,zones.u)))
        assert d.u.notna().all()
        d["source"] = d.star.str.replace(" ","")
        d.to_csv(f"{name}_{tag}.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    name,t,p,method = sys.argv[1:]
    test(name,float(t),float(p),method=="network")
