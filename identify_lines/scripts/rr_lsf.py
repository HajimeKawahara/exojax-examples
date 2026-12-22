"""Fit the instrumental width on the RRISA A0 spectra, away from the search."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from profiles import fwhm
from rr_science import C,DX,atmosphere,spectra


def fit(sky,x,y,unc,good,lo,hi,start):
    ix = np.arange(len(x))
    take = good&(ix>=lo)&(ix<hi)
    if take.sum()<135:
        return {}
    u,z = sky
    selected = (u>x[lo]-50.)&(u<x[hi-1]+50.)
    u,z = u[selected],z[:,selected]
    t = 2*(x[take]-x[lo])/(x[hi-1]-x[lo])-1.
    design = np.polynomial.legendre.legvander(t,4 if hi-lo<1000 else 9)
    def predict(p):
        col = np.exp(p[:4])
        spectrum = np.exp(-col@z)
        blur = gaussian_filter1d(spectrum,np.exp(p[4])/(2.35482*DX))
        return np.interp(x[take]-p[5]-p[6]*t,u,blur)*np.exp(design@p[7:])
    def loss(p):
        return np.r_[(predict(p)-y[take])/unc[take],p[:4]/[1.6,.3,.3,.4],
                      p[5:7]/[1.5,1.],p[7:]/.2]
    n = design.shape[1]
    low = np.r_[-3.5,-1.,-1.,-1.,np.log(4.),-5.,-3.,np.full(n,-.7)]
    high = -low
    high[4] = np.log(22.)
    p = np.r_[np.zeros(4),np.log(start),np.zeros(n+2)]
    sol = least_squares(loss,p,bounds=(low,high),loss="soft_l1",max_nfev=55)
    p = sol.x
    mad = np.median(abs(predict(p)-y[take]))
    # Local curvature estimates control weights. They omit atmospheric systematics.
    se = np.sqrt(np.linalg.pinv(sol.jac.T@sol.jac)[4,4])
    ok = sol.success and se<.1 and mad<.035 and not sol.active_mask[4:7].any()
    return dict(n=take.sum(),mad=mad,ratio_se=se,ok=ok,success=sol.success,
                water=np.exp(p[0]),ch4=np.exp(p[1]),co2=np.exp(p[2]),dry=np.exp(p[3]),
                fwhm=np.exp(p[4]),R=C/np.exp(p[4]),shift=p[5],slope=p[6],bounds=abs(sol.active_mask).sum())


def run(name,orders):
    tags = ["rrSpring","rrFeb","rrMarch"]
    data = {t:spectra(t) for t in tags}
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    rows = []
    for m in orders:
        w = np.concatenate([s[m][:,0] for log,s in data.values()])
        sky = atmosphere(C*np.log(w.min())-10.,C*np.log(w.max())+10.)
        for tag,(log,obs) in data.items():
            for (day,std),g in log.groupby(["civil","standard_id"]):
                group = obs[m][g.index]
                # Recover the standard divided by its smooth response and Vega.
                # The identical science numerator cancels.
                with np.errstate(invalid="ignore",divide="ignore"):
                    tr = group[:,8]/group[:,1]
                    y = tr[0]
                    var = group[0,6]*(y/group[0,5])**2
                    np.testing.assert_allclose(np.nanmedian(abs(tr-y),axis=1),0.,atol=.001)
                x = C*np.log(group[0,0])
                good = np.isfinite(y+var)&(var>0)&(y>.04)&(y<1.25)
                for t in centers:
                    good &= abs(x-C*np.log(t)-18.+g.bvc.mean())>115.
                unc = np.sqrt(.008**2+var)
                start = fwhm(w.mean()) if tag=="rrSpring" else C/45000.
                for label,lo,hi in [("all",85,2010),("blue",85,775),("center",680,1430),("red",1350,2010)]:
                    d = fit(sky,x,y,unc,good,lo,hi,start)
                    key = dict(order=m,tag=tag,civil=day,standard_id=std,standard=g.standard.iloc[0],
                               count=len(g),part=label,fiducial=start)
                    rows.append(dict(**key,**d))
        print(m,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(name+".csv",index=False,float_format="%.10g")


if __name__=="__main__":
    run(sys.argv[1],list(map(int,sys.argv[2:])))
