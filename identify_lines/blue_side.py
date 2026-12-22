"""Separate the blue H2O and CO coincidences in the 2.34465 micron window."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import BASE,C,CO,carbon_monoxide,partition,states,strengths,water

E = Path("mceg/evidence")
SITE = 2.34465


def catalogue():
    z = states()
    d = water(42,1.e-24)
    u,l = z["labels"][d.u],z["labels"][d.l]
    pairs = d[np.all(u[:,:3]==[1,0,0],axis=1)&np.all(l[:,:3]==0,axis=1)
              &(u[:,4]==13)&(l[:,4]==12)&(d.ju==d.jl+1)&d.ju.between(17,24)]
    pairs = pairs.merge(pd.read_csv("data/bt203500.dat"),validate="1:1")
    assert len(pairs)==16 and (pairs.groupby("ju").size()==2).all()
    pairs["w24"] = pairs.nu+pairs.du-pairs.dl
    for _,g in pairs.groupby("ju"):
        pairs.loc[g.index,"center"] = np.average(g.w24,weights=g.S)
    pairs["site"] = np.where(pairs.ju==21,SITE,1.e4/pairs.center)
    pairs["vel"] = C*np.log(1.e4/pairs.center/SITE)
    edges = pd.read_csv("data/edges.dat")
    edges = edges[edges.u.isin(pairs.u)&edges.l.isin(np.r_[pairs.l,pairs.u])]
    assert "24virt.4207-pert" in edges.tag.values
    edges.assign(w24=z["w24"][edges.u]-z["w24"][edges.l]).to_csv("blue_edges.csv",index=False)
    a = carbon_monoxide()
    v = np.loadtxt(CO+".states.bz2",usecols=4,dtype=int)
    co = a[(v[a.u-1]==3)&(v[a.l-1]==1)&(a.ju==a.jl+1)&a.jl.between(78,86)].copy()
    assert len(co)==9
    co["vel"] = C*np.log(1.e4/co.nu/SITE)
    for t in (1300,1800,2500,3200):
        for frame,base in [(pairs,BASE),(co,CO)]:
            frame[f"S{t}"] = strengths(t,frame.A.values,frame.g.values,frame.nu.values,
                                        frame.el.values,partition(base))
    pairs.to_csv("blue_water.csv",index=False,float_format="%.14g")
    co.to_csv("blue_co.csv",index=False,float_format="%.14g")
    return co


def spot(co):
    from sunspot import atlas
    x = np.arange(-.12,.121,.005)
    for i in range(1,5):
        nu,f,ok = atlas(i)
        for line in co.itertuples():
            good = np.interp(line.nu+x,nu,ok.astype(float))==1.
            y = np.interp(line.nu+x,nu,f)
            # Incomplete cores have no fitted depth or velocity.
            keep = abs(x)<.04
            present = good[keep].mean()
            outer = (abs(x)>.075)&good
            valid = present>=.85 and outer.sum()>=8
            depth = shift = np.nan
            if valid:
                core = keep&good
                j = np.argmin(y[core])
                depth = 1.-y[core][j]/np.median(y[outer])
                shift = x[core][j]
            yield dict(spectrum=i,j=line.jl,nu=line.nu,coverage=present,depth=depth,shift=shift)


def changes(o,record,parts):
    from opacity import xs
    from source_library import local,trace
    a = pd.read_csv(E/"blue_water.csv").query("ju>=20")
    co = pd.read_csv(E/"blue_co.csv")
    co = co[co.S>=o.bg["cutoff"]]
    b = o.bg
    hot = record["co"]*o.units*xs(o.grid,co,CO,b["temp"],b["pressure"],b["h2"],b["wings"])
    assert (record["co"]*b["co"]-hot).min()>-1.e-8
    y = a.assign(nu=a.w24,el=a.el+a.dl)
    old,new = o.absorption(a),o.absorption(y)
    assert (record["h2o"]*b["h2o"]-old).min()>-1.e-8
    center = o.absorption(o.lines.query("u==203761 and l==175222"))
    shift = record["ch4"]*trace(o,"HITEMP")["full"]-parts[1]
    out = local(o,record,parts)
    for k,x in dict(pairs=new-old,reverse=o.absorption(a.assign(nu=2*a.nu-a.w24))-old,
                    bt2=o.absorption(y.assign(A=y.bt2_A))-old,
                    omit=-old,weak=.75*new-old,strong=1.25*new-old,
                    low_center=-.1*center,high_center=.1*center,
                    no_r=-hot,more_r=9.*hot,ht_pairs=shift+new-old,
                    ht_strong=shift+1.25*new-old,ht_omit=shift-old).items():
        out[k] = o.response(x)
    return out


if __name__=="__main__":
    if len(sys.argv)==1:
        pd.DataFrame(spot(catalogue())).to_csv("blue_spot.csv",index=False,float_format="%.10g")
    else:
        from source_library import make
        sites = pd.read_csv(E/"blue_water.csv").query("ju>=20").site.unique()
        make(sys.argv[1],76,"MMfull","NHfull",changes,True,sites)
