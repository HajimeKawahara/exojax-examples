"""Predict telluric residuals on withheld targets from the rest of each order."""

from zipfile import ZipFile
import warnings

import numpy as np
import pandas as pd

from epochs import exposures
from frames import CHECKS, OVERLAP, native
from telluric import C, V, VMR, column_templates, parameters, read_order, fwhm

MODES = list(VMR)+["shift","width","OH","product"]
SCALES = np.array([.1]*len(VMR)+[.3,.05,.03,1.])


def field(w,params,oh):
    # Tile the order using the existing line-by-line model. Exclude tile margins.
    lo,hi = C*np.log(w[[0,-1]])
    u = np.arange(lo-35,hi+36,.5)
    a = np.empty((len(u),1+len(VMR)))
    for i in range(0,len(u),400):
        center = u[i]+100.
        block = u[i:i+400]
        t,g = column_templates(np.exp(center/C),params)
        x = C*np.expm1((block-center)/C)
        a[i:i+400] = np.stack([np.interp(x,V,z) for z in [t,*g]],axis=1)
    t = a[:,0].clip(.005)
    d = np.gradient(t,u)
    sigma = fwhm(w.mean())/2.35482
    v = C*np.log(oh[:,0]/1.e4)
    use = (v>u[0]-50)&(v<u[-1]+50)
    emission = np.exp(-.5*((u[:,None]-v[use])/sigma)**2)@(oh[use,1]/1000.)
    return u,np.column_stack([a,d/t,sigma**2*np.gradient(d,u)/t,emission/t.clip(.3)])


def estimate(spec,bvc,c,m,centers,field_data):
    rv,flux,err,y = native(spec,c,m,centers)
    w,_,_,base,good,_,_ = read_order(c,m)
    keep = good&(w>w[0]+.001)&(w<w[-1]-.001)
    for t in centers:
        keep &= abs(C*np.log(w/t)-rv)>100.
    x = spec[:,:,0]
    v = C*np.log(x)-C*np.log1p(bvc[:,None]/C)
    u,g = field_data
    values = np.stack([np.interp(v,u,a) for a in g.T],axis=-1)
    trans = values[:,:,0]
    f = np.interp(x,w,base)
    # Leading covariance from dividing convolved stellar × telluric spectra.
    product = (fwhm(w.mean())/2.35482)**2*np.gradient(f,axis=1)/np.gradient(v,axis=1)*values[:,:,-3]
    design = np.concatenate([values[:,:,1:-1]*f[:,:,None],values[:,:,-1:],product[:,:,None]],axis=-1)
    design = design*SCALES
    fit = np.isfinite(y)&(np.interp(x,w,keep.astype(float))==1)&(trans>.35)&(abs(y)<.30)
    coef = []
    for i,use in enumerate(fit):
        a,b = design[i,use],y[i,use]
        q = np.hypot(err[i,use],.02)
        wgt = 1./q
        p = np.zeros(len(MODES))
        p[-1] = 1.
        for _ in range(4):
            h = a*wgt[:,None]
            z = np.linalg.solve(h.T@h+np.eye(len(p)),h.T@(b*wgt)+p)
            wgt = (1.+((b-a@z)/q)**2)**(-.25)/q
        coef.append(z)
    return C*np.log(x/(1+rv/C)),y,trans,design,np.array(coef),fit.sum(axis=1)


def score(x,y,trans,design,beta,t,day):
    v = x-C*np.log(t)
    use = np.flatnonzero((abs(v)<=55).any(axis=0))
    v,y,trans = v[:,use],y[:,use],trans[:,use]
    prediction = design[:,use]*beta[:,None]
    mask = (abs(v)<=35)&np.isfinite(y)&(abs(y)<.4)&(trans>.35)
    rows = []
    for n in np.unique(day):
        ok = mask&(day[:,None]==n)
        center = ok&(abs(v)<6)
        if ok.sum()<8:
            continue
        a,r = prediction[ok],y[ok]
        row = dict(day=n,pixels=len(r),central=center.sum(),raw=np.mean(r**2),
                   after=np.mean((r-a.sum(axis=1))**2),
                   observed=np.median(y[center]) if center.any() else np.nan,
                   predicted=np.median(prediction[center].sum(axis=1)) if center.any() else np.nan)
        for j,k in enumerate(MODES):
            row[k] = np.mean(2*r*a[:,j]-a[:,j]**2)
        rows.append(row)
    # Compare night-to-night differences after cancelling arbitrary fixed defects.
    # Interpolate data and predictions identically and exclude masked intervals.
    grid = np.arange(-34,35,2)
    values = []
    for i in range(len(v)):
        a = np.column_stack([y[i],prediction[i]])
        a[~mask[i]] = np.nan
        values.append(np.stack([np.interp(grid,v[i],z,left=np.nan,right=np.nan) for z in a.T],axis=1))
    values = np.array(values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        avg = np.array([np.nanmean(values[day==n],axis=0) for n in np.unique(day)])
        diff = avg-np.nanmean(avg,axis=0)
        diff[:,np.isfinite(avg[:,:,0]).sum(axis=0)<10] = np.nan
        diff -= np.nanmean(diff,axis=1,keepdims=True)
    r = diff[:,:,0]
    a = diff[:,:,1:]
    obj = np.nansum(r*r)
    den = np.nansum(a.sum(axis=-1)**2)
    cross = np.nansum(r*a.sum(axis=-1))
    detail = dict(changes=np.isfinite(r).sum(),dynamic_r2=(2*cross-den)/obj if obj else np.nan,
                  scale=cross/den if den else np.nan)
    for k,g in zip(MODES,a.transpose(2,0,1)):
        detail["dyn_"+k] = np.nansum(g*(2*r-g))/obj if obj else np.nan
    return rows,detail


if __name__=="__main__":
    targets = pd.read_csv("mceg/evidence/open.csv")
    pairs = list(zip(targets.order,targets.target))+OVERLAP+CHECKS
    centers = pd.read_csv("table4.csv").rest_um
    atmosphere = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(name,atmosphere) for name in VMR]
    oh = np.loadtxt("data/rousselot.dat")
    results,detail,coefficients = [],[],[]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        for m in sorted(set(o for o,t in pairs)):
            f,bvc,day = exposures(archive,m)
            field_data = field(np.array([f[:,:,0].min(),f[:,:,0].max()]),params,oh)
            data = {c:estimate(f,bvc,c,m,centers,field_data) for c in "AB"}
            for c,other in zip("AB","BA"):
                x,y,tr,d,z,n = data[c]
                coefficients.append(pd.DataFrame(z*SCALES,columns=MODES).assign(
                    component=c,order=m,day=day,bvc=bvc,controls=n))
                for o,t in pairs:
                    if m!=o:
                        continue
                    for source in [c,other]:
                        key = dict(component=c,order=m,target=t,training=source)
                        rows,item = score(x,y,tr,d,data[source][4],t,day)
                        tab = pd.DataFrame(rows).assign(**key)
                        detail.append(tab)
                        results.append(dict(**key,**item,nights=len(rows),
                            wins=(tab.after<tab.raw).sum(),r2=1-tab.after.mean()/tab.raw.mean(),
                            core=tab.observed.median(),prediction=tab.predicted.median(),
                            **{k:tab[k].mean()/tab.raw.mean() for k in MODES}))
            print(m,len(results),flush=True)
    pd.concat(coefficients).to_csv("foreground_fit.csv",index=False,float_format="%.8g")
    pd.concat(detail).to_csv("foreground_nights.csv",index=False,float_format="%.8g")
    pd.DataFrame(results).to_csv("foreground.csv",index=False,float_format="%.8g")
