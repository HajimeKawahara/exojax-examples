"""Test the common water intensity perturbation in warmer CRIRES+ controls."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import BASE,C
from opacity import xs
from stellar import GRID,VMR,compare,cross_sections,parameters,sky,sky_offset,spectra
from sulfide_common import E


def bank(t,m,temp,p):
    a = pd.read_csv(E/"sulfide_water.csv").query("order==@m").sort_values("slot")
    b = pd.read_csv(E/"sulfide_common.csv").query(
        "order==@m and sample=='rr' and cut==.85").set_index("choice")
    old,co,_ = cross_sections(t,a,temp,p,variants={})
    grid = 1.e4/t*np.exp(-GRID[::-1]/C)
    def opacity(d):
        return 1.e22*xs(grid,d,BASE,np.array([temp]),np.array([p]))[0,::-1]
    clean = a.assign(nu=a.nu+(a.du-a.dl).fillna(0.),el=a.el+a.dl.where(a.du.notna(),0.))
    basis = np.stack([opacity(clean.loc[[i]]) for i in a.index])
    ref = old-opacity(a)+basis.sum(0)
    assert ref.min()>=-1.e-7
    v = {}
    for case in ["bound3","bound10","BT2"]:
        delta = b.loc[case,[f"d{i}" for i in range(6)]].to_numpy(float)@basis
        v["proposal" if case=="bound10" else case] = ref+delta
        v["reverse_"+case] = ref-delta
    j = np.argmin(abs(clean.nu.values-1.e4/t))
    v.update(omit=ref-basis[j],more=ref+.1*basis[j],less=ref-.1*basis[j],native=old)
    return (ref,co,v),int(a.u.iloc[j])


def run(name,temp,p):
    stars = pd.read_csv(E/"kDwarfs.csv").query(
        "water_contrast>4 and abs(odd-water)<=2 and abs(even-water)<=2")
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    out = [],[],[]
    nearest = {}
    for t,m in [(2.07405,86),(1.98139,90)]:
        models,nearest[t] = bank(t,m,temp,p)
        earth = {}
        for star in stars.itertuples():
            for s in spectra(Path("data")/star.filename):
                if s[1][0]-10<=C*np.log(t)+star.rv<=s[1][-1]+10:
                    k = sky_offset(star.filename,star.rv)
                    if k not in earth:
                        earth[k] = sky(t,params,k)
                    compare(star,s,t,models,earth[k],centers,out,k)
        print(t,nearest[t],len(out[0]),len(out[1]),flush=True)
    for tag,d in zip(("fits","scores","samples"),(pd.DataFrame(out[0]),pd.DataFrame(out[1]),pd.concat(out[2]))):
        d["nearest"] = d.target.map(nearest)
        d.to_csv(f"{name}_{tag}.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    name,temp,p = sys.argv[1:]
    run(name,float(temp),float(p))
