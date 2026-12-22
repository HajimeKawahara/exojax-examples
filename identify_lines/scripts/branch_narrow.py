"""Compare transferred water line changes in slowly rotating K-band controls."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from branch_exact import E, targets
from catalog import BASE, C, water
from opacity import xs
from stellar import GRID, VMR, compare, cross_sections, parameters, sky, sky_offset, spectra


def bank(t, rows, temp, pressure):
    grid = 1.e4/t*np.exp(-GRID[::-1]/C)
    def absorption(a, width=1.):
        return 1.e22*xs(grid,a,BASE,np.array([temp]),np.array([pressure*width]))[0,::-1]
    cluster = t==2.14736
    if cluster:
        d = water(46,1.e-26)
        rows = d[abs(C*np.log(1.e4/d.nu/t)+12.)<10.]
    old,co,options = cross_sections(t,rows,temp,pressure,variants={})
    group = absorption(rows)
    assert group.max()>0 and (old-group).min()>-1.e-8
    options["omit"] = old-group
    if cluster:
        top = rows.nlargest(3,"S")
        assert set(top.u)=={395461,519671,320534}
        three = absorption(top)
        options.update(proposal=old+three,local=old+group,omit_three=old-three)
        for u in top.u:
            options[f"add_{u}"] = old+absorption(top[top.u==u])
        net = top.dropna(subset=["du","dl"])
        options["W2024"] = old-absorption(net)+absorption(
            net.assign(nu=net.nu+net.du-net.dl,el=net.el+net.dl))
    else:
        weak = (1.-rows.strength.item())*group
        w = rows.width.item()
        options.update(proposal=old-weak,strong=old+weak,
                       narrow=old-group+absorption(rows,w),
                       wide=old-group+absorption(rows,2.-w))
    return old,co,options


def run(name,temp,p,cluster_bank=None):
    sites = pd.concat([targets(m) for m in (76,79,81,83)],ignore_index=True)
    assert len(sites)==sites.site.nunique()==19
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,sites.site,
                              pd.read_csv("anchors.csv").target])
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    stars = [(r,list(spectra(Path("data")/r.filename)))
             for r in pd.read_csv(E/"kDwarfs.csv").itertuples()
             if r.water_contrast>4 and max(abs(r.odd-r.water),abs(r.even-r.water))<=2.]
    out = [],[],[]
    for t in ([2.14736] if cluster_bank else np.r_[2.14736,sites.site]):
        matches = [(s,b) for s,data in stars for b in data
                   if b[1][0]-10<=C*np.log(t)+s.rv<=b[1][-1]+10]
        if not matches:
            continue
        models = cluster_bank(temp,p) if cluster_bank else bank(t,sites[sites.site==t],temp,p)
        earth = {}
        for star,piece in matches:
            offset = sky_offset(star.filename,star.rv)
            if offset not in earth:
                earth[offset] = sky(t,params,offset)
            compare(star,piece,t,models,earth[offset],centers,out,offset)
        print(t,len(out[0]),len(out[1]),flush=True)
    for tag,d in zip(("fits","scores","samples"),(pd.DataFrame(out[0]),pd.DataFrame(out[1]),pd.concat(out[2]))):
        d["u"] = d.target.map(sites.set_index("site").u).fillna(0).astype(int)
        d.to_csv(f"{name}_{tag}.csv",index=False,float_format="%.11g")


if __name__=="__main__":
    name,temp,p = sys.argv[1:]
    run(name,float(temp),float(p))
