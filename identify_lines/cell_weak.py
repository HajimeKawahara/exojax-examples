"""Check the sensitivity of the hot methane shape test to missing weak lines."""

import numpy as np
import pandas as pd

from gas_cell import prediction
from mm_opacity import weak


if __name__=="__main__":
    d = pd.read_csv("mceg/evidence/cellMM_profiles.csv")
    f = pd.read_csv("mceg/evidence/cellMM_fits.csv")
    a,table,err = weak([61])
    keep = a.nu.between(6134.,6157.)
    nu,i = np.unique(a.nu[keep],return_inverse=True)
    # J does not enter the proxy broadening for the cell. Collapse at fixed nu.
    lines = pd.DataFrame(dict(nu=nu,el=0.))
    d["weak"] = 0.
    for row in f[f.nominal>=700].itertuples():
        sel = (d.file==row.file)&(d.degree==row.degree)
        # Use the lowest tabulated temperature for 700 K and leave cold scans
        # unchanged. Weak groups lack an energy label, so hold them fixed.
        lines[str(row.temp)] = np.bincount(i,weights=table(max(row.temp,750.))[keep])
        x = d.nu[sel].values
        y = prediction(x,lines,row._asdict())["low"](x)*row.scale
        d.loc[sel,"weak"] = y
        print(row.temp,row.vmr,row.degree,y.mean(),y.max(),err)
    assert np.isfinite(d.weak).all()
    d["low"] += d.weak
    d["residual"] -= d.weak
    d.to_csv("cellWeak_profiles.csv",index=False,float_format="%.12g")
