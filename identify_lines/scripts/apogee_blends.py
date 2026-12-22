"""Hold the APOGEE H-band blends and comparison transitions out of the column fit."""

import sys

import jax
import numpy as np
import pandas as pd

from alternatives import change
from apogee_rv import C, E, R, spectrum
from feh_scales import REFS, TARGET
from hydrides import iron
from narrow import variants
from opacity import CO, water_lines, xs
from source_library import iron_groups
from thermal_sequence import SLOPE, model, test

SLOPE[2100] = .045


def library(m,temp):
    o,fixed,gases,edits = model(m,temp)
    b = o.bg
    gases["co"] = 4.e-4*b["co"]
    if m==110:
        o.lines = water_lines(o.grid,b["cutoff"],b["wings"])
        o.response = lambda dt:dt
        net = pd.read_csv(E/"network.csv",index_col="level")
        prior = pd.read_csv(E/"spin_prior.csv")
        edits["pair"] = "h2o",o.level_response(variants(TARGET,net,prior)["proposal"])
        single,local,strong = iron_groups()
        for key,group,factor in [("no_line",single,0),("double_line",single,2),("no_local",local,0),
                                 ("double_local",local,2),("no_strong",strong,0)]:
            edits[key] = "feh",.001*iron(o,group,factor)-gases["feh"]
        triplet = pd.read_csv(E/"co_triplet_lines.csv")
        d = pd.read_csv(E/"co_update.csv").merge(triplet[["u","l"]],validate="1:1")
        assert len(d)==9
        def depth(lines):
            return 4.e-4*o.units*xs(o.grid,lines,CO,b["temp"],b["pressure"],b["h2"],b["wings"])
        original = depth(d.assign(nu=d.stored))
        edits["no_triplet"] = "co",-original
        edits["new_co"] = "co",depth(d.assign(nu=d.position,el=d.energy,A=d.rate))-original
        targets = np.r_[TARGET,REFS,1.6340953,1.e4/triplet.query("member!=0").nu]
    else:
        assert m==118
        d = pd.read_csv(E/"jThirteen118_lines.csv")
        lines = o.lines.merge(d.query("l in [169346,175220]")[["u","l"]],validate="1:1")
        assert len(lines)==2
        original = o.absorption(lines)
        for key,kind,value in [("no_doublet","strength",0),("weaker","strength",.85),
                               ("stronger","strength",1.15),("narrow","width",.75),
                               ("wide","width",1.25)]:
            edits[key] = "h2o",change(o,lines,kind,value,original)
        targets = np.array([1.51877,1.52085,1.52595])
    emit = jax.jit(lambda t:o.art.run(t,b["temp"]))
    o.emit = lambda t:np.asarray(emit(t))
    sites = pd.DataFrame(dict(target=targets,v1=np.where(targets==1.51877,-37.,0.)))
    return (o,b["cia"],gases,edits),sites


def inspect(m,temp,register):
    bank,sites = library(m,temp)
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,sites.target])
    rv = pd.read_csv(E/(register+"_rv.csv")).query("leave<=2 and agree>=5 and corr>=.15")
    data = pd.read_csv(E/"apogee_visits.csv").merge(rv[["file","rv","spin"]],validate="1:1")
    for r in data.itertuples():
        d = spectrum(r)
        w,f,e,g,tr,sky,bits = [d[k].ravel() for k in ("w","f","e","good","tr","sky","bits")]
        x = C*np.log(w)+r.bc-r.rv
        good = g&(tr>=.85)&(e<np.median(f[g])*.3)
        for row in test(bank,m,temp,sites,guard,r.file,x,f,good,r.spin,C/R,0):
            core = good&(abs(x-C*np.log(row["target"]))<=7.)
            def med(a):
                return np.median(a[core]) if core.any() else np.nan
            yield dict(**row,star=r.apogee_id,spin=r.spin,snr=r.snr,abs_G=r.abs_G,topo=r.rv-r.bc,
                       core=core.sum(),clean=(core&(bits==0)).sum(),sky=med(sky)/med(f),trans=med(tr),
                       error=med(e)/med(f))


if __name__=="__main__":
    name,m,temp,register = sys.argv[1:]
    table = pd.DataFrame(inspect(int(m),int(temp),register))
    assert len(table)
    table.to_csv(name+".csv",index=False,float_format="%.10g")
