"""Check extrapolating the CO–H2 population rates by rotational step."""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.constants import Boltzmann, c

from exojax.utils.constants import hcperk


@cache
def table():
    lines = [s for s in Path("data/CO_Yang2010.dat").read_text().splitlines()
             if s.strip() and not s.startswith("!")]
    assert lines[0]=="CO" and int(lines[2])==41 and int(lines[85])==2
    rates = np.zeros((41,17,25))
    for i,kind,f in [(86,"pH2",.25),(910,"oH2",.75)]:
        assert kind in lines[i] and "Yang" in lines[i]
        assert [int(x) for x in lines[i+1:i+3]]==[820,25]
        t = np.fromstring(lines[i+3],sep=" ")
        assert len(t)==25 and np.all(np.diff(t)>0)
        if i==86:
            temp = t
        np.testing.assert_array_equal(t,temp)
        raw = np.loadtxt(lines[i+4:i+824])
        j,k = raw[:,1:3].astype(int).T-1
        use = j-k<=16
        rates[j[use],(j-k)[use]] += f*raw[use,3:]
    assert np.all(rates[16:,1:]>0.)
    return temp,rates


def transfer():
    t,d = table()
    for stop in [25,30,35]:
        for j in range(stop+1,41):
            for i in np.flatnonzero(t>=200.):
                known = d[j,1:,i]
                # Assess the rates separately from the relative shape.
                for label,value in [("constant",d[stop,1:,i]),
                                    ("trend",d[stop,1:,i]*(d[stop,1:,i]/d[stop-8,1:,i])**((j-stop)/8))]:
                    scaled = value/value.sum()*known.sum()
                    yield dict(method=label,limit=stop,J=j,temp=t[i],
                               relative=abs(value-known).sum()/known.sum(),
                               shape=abs(scaled-known).sum()/known.sum(),
                               odd=known[::2].sum()/known.sum())


def h2_shape(lines,g,t,p,base,trend=True):
    # A sensitivity test. Excitation rates do not fix optical coherences.
    # Use thermal reciprocity and match the baseline coupling scale
    # relative to the diagonal widths.
    temp,d = table()
    assert temp[0]<=t<=temp[-1]
    k,previous = [np.array([np.interp(t,temp,row) for row in d[last]]) for last in (40,32)]
    j = lines.jl.to_numpy()
    rho = (2*j+1)*np.exp(-lines.el.to_numpy()*hcperk/t)
    i,l = np.tril_indices(len(j),-1)
    density = .85*p*1.e5/(Boltzmann*t)*1.e-6
    w = np.zeros_like(base)
    step = j[i]-j[l]
    rate = k[step]
    if trend:
        # Average log rates for the lower and upper rotational ladders.
        rate = rate*(rate/previous[step])**((j[i]+.5-40.)/8.)
    w[i,l] = -density*rate*np.sqrt(rho[i]/rho[l])/(2*np.pi*c*100.)
    w += w.T
    def radius(a):
        return np.linalg.eigvalsh(-a/np.sqrt(g[:,None]*g[None,:]))[-1]
    factor = radius(base)/radius(w)
    return w*factor,dict(factor=factor,unscaled=radius(w))


if __name__=="__main__":
    rows = pd.DataFrame(transfer())
    rows.to_csv("co_extrapolation.csv",index=False,float_format="%.10g")
    print(rows.groupby(["method","limit"])[["relative","shape","odd"]].median())
