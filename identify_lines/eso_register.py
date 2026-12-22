"""Identify the two CRIRES+ traces and calibrate the resolution off target."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, percentile_filter

from rr_lsf import fit
from rr_register import register
from rr_science import C,E,atmosphere,read_order


def load(data,key):
    x,f,e,a = data[key]
    # Supply coordinates at invalid detector edges for the convolution only.
    i = np.arange(len(x))
    ok = np.isfinite(x)
    f[~ok] = e[~ok] = a[~ok] = np.nan
    x[~ok] = np.polyval(np.polyfit(i[ok],x[ok],3),i[~ok])
    assert (np.diff(x)>0.).all()
    return x,f,e,a


def standard(x,f):
    ok = np.isfinite(f)
    y = np.interp(x,x[ok],f[ok])
    cont = gaussian_filter1d(percentile_filter(y,93,161),45.)
    return f/np.maximum(.25*np.nanmedian(f),cont)


def run():
    data = np.load("data/eso_split.npz")
    log = pd.read_csv(E/"eso_split.csv")
    centers = np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target]
    rows,lsf = [],[]
    for chip,group in log.groupby("chip"):
        a,b = [load(data,k) for k in group.key.iloc[:2]]
        sky = atmosphere(min(a[0][0],b[0][0])-20.,max(a[0][-1],b[0][-1])+20.)
        for j,(x,f,e,_) in enumerate((a,b)):
            scale = np.nanpercentile(f,80)
            y,err = f/scale,np.hypot(.007,e/scale)
            ok = np.isfinite(y+err)&(y>.04)&(y<1.5)
            for t in centers:
                ok &= abs(x-C*np.log(t))>115.
            for h in (1.94509,2.16612):
                ok &= abs(x-C*np.log(h))>490.
            d = fit(sky,x,y,err,ok,15,2033,C/55000.)
            lsf.append(dict(chip=chip,frame=j,**d))
        for r in group.iloc[2:].itertuples():
            x,f,e,narrow = load(data,r.key)
            # Match nod positions. The telluric division here is only for ID.
            x0,f0,_,_ = a if r.nod=="A" else b
            tr = np.interp(x,x0,standard(x0,f0))
            for h in (1.94509,2.16612):
                tr[abs(x-C*np.log(h))<490.] = np.nan
            tr[tr<.35] = np.nan
            dummy = SimpleNamespace(file=r.key,object=str(r.trace),standard="HD93563",
                                    civil=20230102,bvc=r.bvc)
            for m in range(72,95):
                w = read_order("A",m)[0]
                if min(x[-1],C*np.log(w[-1]))-max(x[0],C*np.log(w[0]))<650.:
                    continue
                for extraction,s in [("dual",f),("narrow",narrow)]:
                    spec = [np.exp(x/C),s/tr,(e/tr)**2,None,None,None,None,None,s]
                    for fitrow in register(spec,dummy,m,centers):
                        rows.append(dict(frame=r.frame,trace=r.trace,extraction=extraction,
                                         chip=chip,**fitrow))
        print(chip,len(rows),flush=True)
    d = pd.DataFrame(rows)
    d.to_csv("eso_id.csv",index=False,float_format="%.9g")
    pd.DataFrame(lsf).to_csv("eso_lsf.csv",index=False,float_format="%.9g")
    z = d.pivot(index=["trace","frame","extraction","method","order","chip"],
                columns="candidate",values=["cost","rv"])
    z = pd.DataFrame(dict(ratio=z.cost.B/z.cost.A,rvA=z.rv.A,rvB=z.rv.B))
    print(z.groupby(["trace","extraction","method"]).median().round(3).to_string())


if __name__=="__main__":
    run()
