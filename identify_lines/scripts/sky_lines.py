"""Omit individual terrestrial transitions at fixed off-target calibration."""

import numpy as np
import pandas as pd

from foreground import MODES
from hitran_lines import DTYPE
from sky_split import compare, derivatives, sampled
from telluric import C, VMR, parameters, read_order

SITES = [(86,2.07405,"CO2"),(92,1.94519,"CO2"),(92,1.94519,"H2O"),
         (79,2.24378,"CH4"),(102,1.75665,"H2O"),(103,1.73535,"H2O"),
         (81,2.18466,"H2O"),(82,2.18466,"H2O"),(100,1.78081,"OH")]


def choices(t,m,gas,params,oh,pressure,bvc):
    rv = np.mean([read_order(c,m)[-1] for c in "AB"])
    if gas=="OH":
        nu = 1.e8/oh[:,0]
        strength = oh[:,1]
    else:
        j = list(VMR).index(gas)
        shifted,s,*_ = params[j]
        p = pressure
        nu = (shifted[-1]*p[0]-shifted[0]*p[-1])/(p[0]-p[-1])
        strength = s.sum(axis=0)
        raw = np.fromfile("data/hitran/"+gas+".par",dtype=DTYPE)
        tab = raw["wav"].astype(float)
    v = C*np.log(1.e4/t/nu)-C*np.log1p(rv/C)+C*np.log1p(bvc.mean()/C)
    nearby = np.where(abs(v)<50)[0]
    for i in nearby[np.argsort(-strength[nearby])[:4]]:
        row = dict(gas=gas,nu=nu[i],v=v[i],weight=strength[i])
        if gas=="OH":
            yield row,params,np.delete(oh,i,axis=0)
        else:
            iz, = np.where(abs(tab-nu[i])<2.e-7)[0]
            line = raw[iz]
            row.update({k:line[k].decode().strip() for k in ["iso","globu","globl","locu","locl","ierr"]})
            changed = params.copy()
            changed[j] = tuple(np.delete(z,i,axis=1) for z in params[j])
            yield row,changed,oh


if __name__=="__main__":
    data = dict(np.load("data/native.npz"))
    coeff = pd.read_csv("mceg/evidence/foreground_fit.csv")
    check = pd.read_csv("mceg/evidence/sky_gases.csv")
    oh = np.loadtxt("data/rousselot.dat")
    atm = np.load("data/hitran/standard_atmosphere.npz")
    lines = [parameters(s,atm) for s in VMR]
    groups = [data["day"]==n for n in np.unique(data["day"])]
    rows = []
    for m,t,gas in SITES:
        # Limit copies to relevant transitions before taking out one line.
        p = [tuple(z[:,abs(q[0][0]-1.e4/t)<6.] for z in q) for q in lines]
        ref = derivatives(t,p)
        full = {c:sampled(t,m,c,data,ref,oh) for c in "AB"}
        for key,params,emission in choices(t,m,gas,p,oh,atm["pressure_bar"],data["bvc"]):
            alt = derivatives(t,params)
            for c in "AB":
                grid,y,a = full[c]
                _,other,b = sampled(t,m,c,data,alt,emission)
                # Use the observed support in both fits, even if the change makes
                # an opaque location accessible in the hypothetical spectrum.
                assert np.all(~np.isfinite(y)|np.isfinite(other))
                b[~np.isfinite(y[:,:,0])] = np.nan
                for source in "AB":
                    beta = coeff[(coeff.order==m)&(coeff.component==source)][MODES].values
                    def measure(x):
                        z = (x.sum(axis=2)*beta[:,None,:]).sum(axis=2,keepdims=True)
                        return compare(groups,grid,y,z,["total"])
                    base,drop = measure(a),measure(b)
                    expected = check[(check.order==m)&(check.component==c)&(check.target==t)&
                                     (check.training==source)].r2.item()
                    np.testing.assert_allclose(base["r2"],expected,atol=1.e-7)
                    rows.append(dict(**key,component=c,order=m,target=t,training=source,
                        full=base["r2"],without=drop["r2"],contribution=base["r2"]-drop["r2"],
                        center=base["core_total"]-drop["core_total"]))
        print(m,t,gas,len(rows),flush=True)
    pd.DataFrame(rows).to_csv("atmospheric_lines.csv",index=False,float_format="%.12g")
