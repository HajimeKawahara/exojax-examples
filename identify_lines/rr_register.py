"""Identify the dominant component in each RRISA extraction on control orders."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from check_atlas import C,read_order
from profiles import fwhm

CHECK = [74,75,80,84,87,104,105,107,108,111,112,116,117]


def spectra(tag):
    z = np.load("data/"+tag+".npz")
    log = pd.read_csv("mceg/evidence/"+tag+"_archive.csv")
    spectra = z["spectra"]
    assert len(log)==len(spectra)
    return log,dict(zip(z["orders"],spectra.swapaxes(0,1)))


def smooth(spec,R=45000.):
    w,y,var,_,_,_,_,_,c = spec
    x = C*np.log(w)
    with np.errstate(invalid="ignore",divide="ignore"):
        tr = c/y
        sn = y/np.sqrt(var)
    ok = np.isfinite(sn+tr)&(sn>4.)&(tr>.25)&(tr<1.35)
    y = y/np.nanmedian(y[ok])
    ok &= (y>.05)&(y<3.5)
    width = np.sqrt(max(fwhm(w.mean())**2-(C/R)**2,0.))
    if width==0.:
        return x,np.where(ok,y,np.nan),tr
    sigma = width/(2.35482*np.median(np.diff(x)))
    def blur(a):
        return gaussian_filter1d(np.where(ok,a,0.),sigma,mode="constant")
    support = blur(np.ones_like(y))
    return (x,np.where(support>.95,blur(y)/support.clip(.01),np.nan),
            blur(tr)/support.clip(.01))


def register(spec,record,m,centers):
    x,y,tr = smooth(spec)
    u = x+record.bvc
    keep = np.isfinite(y)&(tr>.73)
    stars = []
    for t in centers:
        keep &= abs(u-C*np.log(t)-18)>113.
    for c in "AB":
        w,f,_,model,good,_,rv = read_order(c,m)
        v = C*np.log(w/(1.+rv/C))
        keep &= (u>v[0]+160)&(u<v[-1]-160)
        keep &= np.interp(u-18,v,good.astype(float))==1.
        stars.append((v,f,model,good))
    if keep.sum()<180:
        return
    u,y = u[keep],y[keep]
    t = (u-u.mean())/np.ptp(u)
    for j,source in enumerate(["coadd","model"],1):
        for c,r in zip("AB",stars):
            v = r[0]
            f = np.interp(v,v[r[3]],r[j][r[3]])
            def loss(p):
                rv,a,b,h,contrast = p
                model = np.interp(u-rv,v,f)
                return (y-np.exp(a+b*t+h*t**2)*(1+contrast*(model-1)))/.015
            init = [18.,np.log(np.median(y)/np.median(f)),0.,0.,1.]
            fit = least_squares(loss,init,loss="soft_l1",bounds=([6,-3,-1,-1,.3],[31,3,1,1,1.65]))
            assert fit.success
            yield dict(file=record.file,object=record.object,standard=record.standard,
                       civil=record.civil,order=m,method=source,candidate=c,pixels=len(y),
                       rv=fit.x[0],contrast=fit.x[-1],cost=fit.cost/len(y),mad=np.median(abs(fit.fun))*.015)


if __name__=="__main__":
    tag = sys.argv[1]
    log,data = spectra(tag)
    centers = np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target]
    rows = []
    for m in CHECK:
        for record,spec in zip(log.itertuples(),data[m]):
            rows.extend(register(spec,record,m,centers))
    d = pd.DataFrame(rows)
    key = ["file","object","standard","civil","method"]
    z = d.pivot(index=key+["order"],columns="candidate",values=["cost","rv"])
    z = pd.DataFrame(dict(ratio=z.cost.B/z.cost.A,rvA=z.rv.A,rvB=z.rv.B))
    d.to_csv(tag+"_registration.csv",index=False,float_format="%.9g")
    result = z.groupby(key).median()
    result["A_better"] = (z.ratio>1).groupby(key).sum()
    result["orders"] = z.groupby(key).size()
    print(result.round(3).to_string())
    result.to_csv(tag+"_templates.csv",float_format="%.9g")
