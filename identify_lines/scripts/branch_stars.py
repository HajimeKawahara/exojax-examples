"""Transfer the water strength test to other L dwarfs and higher J."""

import sys

import numpy as np
import pandas as pd

from catalog import BASE,C,states
from opacity import water_lines,xs
from thermal_sequence import E,data,model,opacity,test

# Same branch and asymmetry series in orders covered by the L comparison.
MORE = {78:[192634],79:[227904],81:[276786],82:[289279],83:[326770,339379]}


def predict(m):
    x = np.load(f"data/op_A{m}.npz")["grid"]
    d = water_lines(x)
    a = pd.read_csv(E/"strength_controls.csv").query("order==@m")
    b = d[d.u.isin(MORE.get(m,[]))&(d.ju==d.jl+1)].copy()
    labels = states()["labels"]
    u,l = labels[b.u],labels[b.l]
    b = b[(l[:,4]==2)&(l[:,5]==l[:,3]-1)&np.all(u-l==[0,0,1,1,2,-1],axis=1)]
    assert len(b)==len(MORE.get(m,[]))
    a = pd.concat([a,b.assign(site=1.e4/b.nu)],ignore_index=True)
    sites = pd.DataFrame(dict(target=a.site,v=0.,v0=0.,v1=0.))
    if m==83:
        sites.loc[len(sites)] = [2.14736,-12.,-12.,-12.]
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,
                            sites.target])
    select = pd.read_csv(E/"thermal_fits.csv").query("order==@m").set_index("name")
    sample = list(data(m,"seqCO" if m<=78 else "seqK"))
    for temp in sorted(select.common.unique()):
        o,fixed,gases,edits = model(m,temp)
        if m>78:
            gases["co"] = 4.e-4*(o.bg["co"]+opacity(o,"13C-16O")/74.)
            fixed = o.bg["cia"]
        lines = o.absorption(a)
        cool = o.absorption(d[d.el<2500.])
        assert (gases["h2o"]-lines).min()>-1.e-8
        def width(k):
            z = o.bg
            return 5.e-4*o.units*xs(o.grid,a,BASE,z["temp"],k*z["pressure"])-lines
        variants = {k:("h2o",dx) for k,dx in dict(weak=-.1*lines,strong=.1*lines,
                    omit=-lines,cool=-.1*cool,all_water=-.1*gases["h2o"],
                    narrow=width(.8),wide=width(1.2)).items()}
        variants["co_column"] = "co",.1*gases["co"]
        if m==83:
            local = d[abs(C*np.log(1.e4/d.nu/2.14736)+12.)<10.]
            three = local[local.u.isin([395461,519671,320534])]
            assert len(three)==3
            variants.update(triple=("h2o",o.absorption(three)),
                            local=("h2o",o.absorption(local)),hot_strong=edits["hot_strong"])
        for label in ("HITEMP","MM"):
            g = gases.copy()
            if label=="MM":
                g["ch4"] = gases["ch4"]+edits["MM"][1]
            variants["no_ch4"] = "ch4",-g["ch4"]
            for args in sample:
                if select.at[args[0],"common"]!=temp:
                    continue
                for row in test((o,fixed,g,variants),m,temp,sites,guard,*args):
                    t = row["target"]
                    info = a[a.site==t]
                    yield dict(methane=label,u=0 if info.empty else int(info.u.item()),**row)


if __name__=="__main__":
    name,order = sys.argv[1:]
    d = pd.DataFrame(predict(int(order)))
    assert d.methane.nunique()==2
    d.to_csv(name+".csv",index=False,float_format="%.10g")
