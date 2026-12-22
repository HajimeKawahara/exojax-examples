"""Generate independent K-band columns near the CO overtone heads."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import ndtr

from blends import ISOTOPES,opacity
from catalog import BASE,CO,partition,states,strengths
from disk import SOURCE
from exojax.rt.emis import ArtEmisPure
from opacity import G,MASS,MMW,background,water_lines,xs
from trace_opacity import absorption,read

HF = "data/exomol/1H-19F__Coxon-Hajig"
MASS[HF] = 20.00623


def share_widths(name):
    for gas in ("H2","He"):
        source = Path(f"data/12C-16O__{gas}.broad")
        dest = Path(f"data/{name}__{gas}.broad")
        if not dest.exists():
            dest.hardlink_to(source)
        assert dest.samefile(source)


def diatomic(base,grid):
    e,g,j = np.loadtxt(base+".states.bz2",usecols=[1,2,3],unpack=True)
    u,l,a,w = np.loadtxt(base+".trans.bz2",unpack=True)
    u,l = u.astype(int)-1,l.astype(int)-1
    nu = e[u]-e[l]
    use = (nu>grid[0]-15)&(nu<grid[-1]+15)
    d = pd.DataFrame(dict(nu=nu,A=a,g=g[u],el=e[l],ju=j[u].astype(int),jl=j[l].astype(int)))
    d["S"] = strengths(1500.,a,g[u],nu,e[l],partition(base))
    return d[use&(d.S>=1.e-26)],np.max(abs(nu[use]-w[use]),initial=0.)


def build(c,m,gas,layers=36):
    # Transfer the published median parameters, using the local MMW, P grid,
    # temperature floor, mixed H2-He widths and an explicit tau=1 anchor.
    t,alpha,logg,center,cloud,co,h2o,ch4,hf,*_ = SOURCE[c]
    b = background(m,c,t,alpha,layers=layers)
    x,temp,p = b["grid"],b["temp"],b["pressure"]
    art = ArtEmisPure(.003,40.,layers,nu_grid=x,nstream=24)
    units = np.asarray(art.opacity_profile_xs(np.ones((layers,1)),np.ones(layers),MMW,10**logg))
    o = SimpleNamespace(grid=x,bg=b,units=units,tau=b["co"])
    edges = np.linspace(np.log10(p[0]),np.log10(p[-1]),layers)
    dp = edges[1]-edges[0]
    cdf = ndtr((np.r_[edges-dp/2,edges[-1]+dp/2]-center)/.3)
    cl = np.diff(cdf)[:,None]/ndtr((cloud-center)/.3)
    water = b["h2o"]*10**(h2o-logg)*G
    out = dict(grid=x,temp=temp,pressure=p,cloud=cl,cia=b["cia"]*10**(-logg)*G,water=water)
    def dtau(d,base,q,scale=1.):
        return q*units*xs(x,d,base,temp,p*scale)
    differences = {}
    for base,key,q in [(CO,"co",10**co),(HF,"hf",10**hf)]:
        d,differences[key] = diatomic(base,x)
        out[key] = dtau(d,base,q)
        if key=="co":
            high = d[(d.jl>=40)&(d.ju>d.jl)]
            out["high"] = dtau(high,base,q)
            out["co_narrow"] = dtau(d,base,q,.5)
            out["co_wide"] = dtau(d,base,q,2.)
            out["co_old"] = b["co"]*10**(co-logg)*G
    # Borrow the major-isotope broadening coefficients for the minor lists.
    ratios = [1/74.,10**(-3.15 if c=="A" else -3.09),10**(-3.35 if c=="A" else -3.26)]
    for (name,mass),q in zip(ISOTOPES.items(),ratios,strict=True):
        base = f"data/{name}__Li2015"
        MASS[base] = mass
        share_widths(name)
        d,differences[name] = diatomic(base,x)
        out[name] = dtau(d,base,q*10**co)
    # A shared water branch competes with CO on several of these orders.
    d = water_lines(x)
    qn = states()["labels"]
    branch = np.all(qn[d.u]-qn[d.l]==[0,0,1,1,2,-1],axis=1)
    d = d[branch&(d.S>=2.e-24)]
    out["branch"] = dtau(d,BASE,10**h2o)
    out["branch_narrow"] = dtau(d,BASE,10**h2o,.5)
    out["ch4"] = 10**ch4*(opacity(o,"CH4") if gas=="HITEMP" else absorption(o,"CH4",read("CH4",x)))
    out["nh3"] = (2.e-6 if c=="A" else 3.e-6)*absorption(o,"NH3",read("NH3",x))
    for key,a in out.items():
        assert np.all(np.isfinite(a)&(a>=0)),key
    print(c,m,gas,"max reference column discrepancies",differences,flush=True)
    return out,dict(component=c,order=m,gas=gas,layers=layers,**differences)


if __name__=="__main__":
    name,order,gas = sys.argv[1:4]
    rows = []
    for c in "AB":
        out,info = build(c,int(order),gas)
        np.savez_compressed(f"{name}_{c}.npz",**out)
        rows.append(info)
    pd.DataFrame(rows).to_csv(name+"_columns.csv",index=False,float_format="%.10g")
