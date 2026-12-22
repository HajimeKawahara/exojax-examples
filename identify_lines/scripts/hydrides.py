"""Fit FeH, H2S and methane simultaneously in the H band."""

from pathlib import Path
from pkgutil import get_data
import sys

import numpy as np
import pandas as pd

from blends import opacity
from catalog import partition,strengths
from exojax.database.core.broadening import doppler_sigma,gamma_exomol
from exojax.database.core.line_strength import line_strength_numpy
from exojax.database.hargreaves.api import MdbHargreaves
from exojax.opacity.initspec import init_modit
from exojax.opacity.modit.modit import xsvector_zeroscan
from sulfur import depth
from telluric import VMR,column_templates,parameters
from trace_fit import fit,install,site

NAMES = ("H2S","CH4","FeH")
PRIOR = np.array([20.,20.,.001])
LIMITS = np.array([45.,400.,.05])
SITES = {100:[1.78081],101:[1.78081],102:[1.75665],103:[1.73535],
         110:[1.62739,1.62640],113:[1.58235,1.5900],118:[1.51877],119:[1.51877]}


def iron(o,ea=None,scale=None):
    base = "data/56Fe-1H__MoLLIST"
    assert Path("data/FeH_Hargreaves2010.csv").read_bytes()==get_data(
        "exojax","data/opacity/FeH_Hargreaves2010.csv")
    # Combine Hargreaves E-A (ExoJAX default one-third intensity) and MoLLIST F-X.
    t,p = o.bg["temp"],o.bg["pressure"]
    grid = o.grid
    dv = np.log(grid[1]/grid[0])
    n = int(10./(grid[1]-grid[0]))
    ext = grid[0]*np.exp(dv*np.arange(-n,len(grid)+n+len(grid)%2))
    def select(x):
        return (x>ext[0])&(x<ext[-1])
    df = MdbHargreaves("data/FeH/Hargreaves2010",nurange=[4050.,6900.]).df
    df = df[select(df.nu_lines)]
    pf = partition(base)
    qr = np.interp(t,*pf)/np.interp(296.,*pf)
    ids,e,g = np.loadtxt(base+".states.bz2",usecols=[0,1,2],unpack=True)
    np.testing.assert_array_equal(ids,np.arange(1,len(e)+1))
    u,l,a = np.loadtxt(base+".trans.bz2",usecols=[0,1,2],unpack=True)
    u,l = u.astype(int)-1,l.astype(int)-1
    v = e[u]-e[l]
    z = select(v)
    u,l = u[z],l[z]
    nu = np.r_[df.nu_lines.values,v[z]]
    if ea is not None:
        # Keep the MODIT nodes fixed when isolating laboratory E-A lines.
        weight = np.r_[ea(df.nu_lines.values),np.zeros(z.sum())]
        assert weight.sum()>0
        if scale is not None:
            # Modify selected E-A lines before MODIT and retain every F-X line.
            weight = 1.+(scale-1.)*weight
    if not len(nu):
        return np.zeros_like(o.tau)
    cont,idx,res,pm = init_modit(nu,ext)
    sigma = np.asarray(doppler_sigma(res,t,57.))
    width = gamma_exomol(p,t,.5,.07)
    rows = []
    for i,temp in enumerate(t):
        s = line_strength_numpy(temp,df.Sij0.values,df.nu_lines.values,df.elower.values,qr[i])
        s = np.r_[s,strengths(temp,a[z],g[u],v[z],e[l],pf)]
        if ea is not None:
            s *= weight
        ng = width[i]*res/nu
        nodes = np.geomspace(ng.min()*.99,ng.max()*1.01,16)
        row = xsvector_zeroscan(cont,idx,res,pm,sigma[i],ng,s,ext,nodes)
        rows.append(np.asarray(row)[n:n+len(grid)])
    return np.maximum(rows,0.)*o.units*1.e-6


if __name__=="__main__":
    from extended import Order

    tag,*orders = sys.argv[1:]
    lines = pd.DataFrame(dict(np.load("data/ayt.npz")))
    params = [parameters(g,np.load("data/hitran/standard_atmosphere.npz")) for g in VMR]
    bvc = np.load("data/native.npz")["bvc"]
    tests,profiles,rows = [],[],[]
    for m in map(int,orders):
        for c in "AB":
            o = Order(c,m,np.concatenate(list(SITES.values())))
            gases = [depth(o,lines),opacity(o,"CH4")*1.e-6,iron(o)]
            x = fit(o,gases,o.keep,PRIOR,LIMITS)
            before = o.direct
            parts = install(o,x,gases,PRIOR)
            ppm = PRIOR*np.exp(x[7:])
            row = dict(**o.diagnostics(),initial=np.std((o.y-before)[o.keep]))
            checks = {}
            for j,(name,z) in enumerate(zip(NAMES,parts)):
                row[name] = ppm[j]
                checks["remove_"+name] = o.response(-z)
                checks["extra_"+name] = o.response(z)
                row["rms_without_"+name] = np.std((o.y-o.direct-checks["remove_"+name])[o.keep])
            rows.append(row)
            print(c,m,ppm,row["rms_direct"],flush=True)
            for t in SITES[m]:
                if o.mask(t).sum()<8:
                    continue
                profile,scores = site(o,t,checks,column_templates(t,params),bvc)
                profiles.append(profile)
                tests.extend(scores)
        for label,d in [("tests",pd.concat(tests)),("profiles",pd.concat(profiles)),("fits",pd.DataFrame(rows))]:
            d.to_csv(tag+"_"+label+".csv",index=False,float_format="%.10g")
