"""Test the six-line NH3 correction in separately calibrated CRIRES+ spectra."""

from pathlib import Path

import numpy as np
import pandas as pd

from ammonia_transfer import SITE,UPPER,delta,family,setup
from crplus import C,WIDTH,calibrate,compare,convolve_rigid_rotation,exposure,read_order


def models(c,m,lines):
    o,_,_,ppm = setup(c,m)
    step = C*np.log(o.grid[1]/o.grid[0])
    v = step*np.arange(-int(60/step),int(60/step)+1)
    ip = np.exp(-4*np.log(2)*(v/WIDTH)**2)
    k = np.asarray(convolve_rigid_rotation(ip,v,read_order(c,m)[5]))
    o.kernel = k/k.sum()
    o.nu = o.grid[::-1]
    o.x = (1.e4*(1+o.rv/C)/o.nu-o.wave.mean())/np.ptp(o.wave)
    inside = slice(len(v)//2+6,-len(v)//2-6)
    # Restore the 2020 positions of the branch for the null hypothesis.
    local = lines[lines.family&lines.u.isin(UPPER)]
    d = delta(o,lines[lines.family],ppm)
    d6 = delta(o,local,ppm)
    base = o.observe(o.flux,o.p)
    prior = base+o.response(d)
    fixed = base+o.response(d-d6)
    bank = {(SITE,"six"):(fixed-prior)[inside],(SITE,"branch"):(base-prior)[inside]}
    return (C*np.log(1.e4/o.nu[inside]),prior[inside],prior[inside],o.rv),bank


if __name__=="__main__":
    data = [exposure(p) for p in sorted(Path("data").glob("ADP*.fits"))]
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    lines = family()
    out = [],[],[]
    for m in (81,82):
        (a,ha),(b,hb) = [models(c,m,lines) for c in "AB"]
        for sci in data:
            if not sci["science"]:
                continue
            for chip,(x,_) in sci["chips"].items():
                if not x[0]<C*np.log(SITE)<x[-1]:
                    continue
                for std in data:
                    if not std["science"] and std["night"]==sci["night"]:
                        fit = calibrate(sci,std,chip,m,a,b,centers,WIDTH)
                        if fit is not None:
                            compare(a,b,ha,hb,fit,out)
        print(m,len(out[1]),flush=True)
    for label,d in zip(["fits","scores","profiles"],[pd.DataFrame(out[0]),pd.DataFrame(out[1]),pd.concat(out[2])]):
        d.to_csv("ammonia_eso_"+label+".csv",index=False,float_format="%.10g")
