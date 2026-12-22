"""Test stellar H2S, CO2, methane and ammonia together on the K orders."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from absorbers import column
from blends import opacity
from crowding import local_modes
from exojax.database.core.broadening import gamma_hitran,gamma_natural
from hitran_lines import DTYPE,records,strength
from model import Order
from rr_science import E,rotate
from sulfur import depth
from trace_fit import fit,install,trace

GASES = ["H2S","CO2","NH3","CH4"]
PRIOR = np.array([20.,.25,2.,20.])
LIMIT = np.array([45.,3.,75.,400.])


def hitran(o,mass,df):
    # Map the 3 bar thin-column helper back to a cross section. Each layer
    # has its own thermal strengths and air widths as a collision proxy.
    x = o.grid
    dv = np.log(x[1]/x[0])
    n = int(10./(x[1]-x[0]))
    grid = x[0]*np.exp(dv*np.arange(-n,len(x)+n+len(x)%2))
    a = df[df.wav.between(grid[0],grid[-1])]
    if a.empty:
        return np.zeros_like(o.tau)
    out = []
    for t,p in zip(o.bg["temp"],o.bg["pressure"]):
        gamma = gamma_hitran(p,t,0.,a.Tdpair.values,a.airbrd.values,a.selbrd.values)
        width = gamma+gamma_natural(a.A.values)
        tau = column(grid,a.wav.values,strength(a,t),width,t,mass,1.)
        out.append(tau[n:n+len(x)])
    return np.array(out)*o.units/(3.e6/(1.e5*2.3*1.66054e-24))


def profiles(o,gases,x,t):
    # Use zero H2S and CO2 as a common baseline for the two additions.
    hs,carbon,nh,ch = install(o,x,gases,PRIOR)
    row = dict(**o.diagnostics(),**dict(zip(GASES,PRIOR*np.exp(x[7:]))))
    for k,a in zip(GASES,[hs,carbon,nh,ch]):
        row["without_"+k] = np.std((o.y-o.direct-o.response(-a))[o.keep])
    here = rotate(o)
    o.tau = o.tau-hs-carbon
    o.flux = o.emit(o.tau)
    f = o.observe(o.flux,o.p)
    a,b = gases[:2]
    variants = dict(H2S=hs,CO2=carbon,both=hs+carbon,sulfur20=20*a,carbon025=.25*b,
                    sulfur45=45*a,carbon3=3*b,moreCH4=ch,lessCH4=-ch,moreNH3=nh,lessNH3=-nh)
    modes = {k:o.response(z) for k,z in variants.items()}
    water,_ = local_modes(o,(t,))
    modes.update({"water"+str(i):v for i,v in enumerate(water.T)})
    return dict(grid=here,flux=f,**modes),row


def build(prefix,m,t):
    s = "aytK" if 1.e4/t<5000 else "ayt"
    sulfur = pd.DataFrame(dict(np.load("data/"+s+".npz")))
    z = np.fromfile("data/hitran/CO2.par",dtype=DTYPE)
    co2 = records(z[np.isin(z["iso"],[b"1",b"2",b"3"])])
    rows = []
    for c in "AB":
        o = Order(c,m,pd.read_csv("anchors.csv").target)
        gases = [depth(o,sulfur),hitran(o,44.,co2)]
        if Path(f"data/traceNH3_{m}_{c}.npz").exists():
            gases.append(trace(o,"NH3")["full"])
        else:
            d = records(np.fromfile("data/candidates.par",dtype=DTYPE))
            gases.append(hitran(o,17.,d[d.id==11]))
        methane = next((tag for tag in ("MMfull","CH4")
                        if Path(f"data/trace{tag}_{m}_{c}.npz").exists()),None)
        gases.append(trace(o,methane)["full"] if methane else opacity(o,"CH4")*1.e-6)
        x = fit(o,gases,o.keep,PRIOR,LIMIT)
        spec,row = profiles(o,gases,x,t)
        rows.append(row)
        np.savez_compressed(prefix+"_"+c+".npz",**spec)
        print(row,flush=True)
    pd.DataFrame(rows).to_csv(prefix+"_fits.csv",index=False,float_format="%.10g")


def evaluate(prefix,library,m,t,tags):
    from rr_register import spectra
    from rr_science import atmosphere,fit as calibrate,test
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    stars = {}
    for c in "AB":
        d = dict(np.load(f"data/{library}_{c}.npz"))
        stars[c] = d.pop("grid"),d.pop("flux"),d
    proposals = [k for k in stars["A"][2] if not k.startswith("water")]
    fits,tests,profiles = [],[],[]
    sky = None
    for tag in tags:
        log,data = spectra(tag)
        ids = pd.read_csv(E/(tag+"_templates.csv")).query("method=='coadd'").set_index("file")
        if sky is None:
            from rr_science import C
            sky = atmosphere(C*np.log(data[m][:,0,0].min())-20,C*np.log(data[m][:,0,-1].max())+20)
        for r,spec in zip(log.itertuples(),data[m]):
            a = ids.loc[r.file]
            c = "A" if a.ratio>1 else "B"
            key = dict(file=r.file,component=c,civil=r.civil,order=m,tag=tag)
            d = calibrate(spec,r.bvc,a["rv"+c],sky,stars[c],centers,45000)
            fits.append(dict(**key,**d["info"]))
            prof,rows = test(d,key,t,proposals)
            profiles.append(prof)
            tests.extend(rows)
        print(tag,m,len(fits),flush=True)
    for label,z in [("fits",pd.DataFrame(fits)),("scores",pd.DataFrame(tests)),("profiles",pd.concat(profiles))]:
        z.to_csv(prefix+"_"+label+".csv",index=False,float_format="%.10g")


if __name__=="__main__":
    name,order,target,*rest = sys.argv[1:]
    if rest:
        evaluate(name,rest[0],int(order),float(target),rest[1:])
    else:
        build(name,int(order),float(target))
