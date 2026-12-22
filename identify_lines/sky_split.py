"""Attribute the changing terrestrial spectrum to individual gases on unseen pixels."""

import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from foreground import MODES
from frames import CHECKS, OVERLAP
from telluric import C, V, VMR, fwhm, parameters, read_order, tau

GASES = [*VMR,"OH"]


def derivatives(t,params):
    # Split each finite difference of the pre-instrument transmission into
    # molecular contributions using the mean transmission along the step.
    dv = V[1]-V[0]
    opacity = np.stack([tau(t,p) for p in params])
    T = np.exp(-opacity.sum(axis=0))
    dx = np.diff(opacity)
    change = dx.sum(axis=0)
    ratio = np.divide(np.diff(T),change,out=-T[1:].copy(),where=abs(change)>1.e-14)
    differences = dx*ratio/dv
    d = np.column_stack([differences[:,0],.5*(differences[:,1:]+differences[:,:-1]),differences[:,-1]])
    sigma = fwhm(t)/2.35482
    def blur(z):
        return gaussian_filter1d(z,sigma/dv,axis=-1)
    raw = blur(T)
    tr = raw.clip(.005)
    shift = blur(d)/tr
    width = sigma**2*blur(np.gradient(d,dv,axis=-1))/tr
    # The floor regularizes the denominator only. Test the derivative of
    # the underlying transmission, avoiding the outer convolution margins.
    inner = abs(V)<80.
    np.testing.assert_allclose(shift.sum(axis=0)[inner],(np.gradient(raw,dv)/tr)[inner],atol=1.e-7)
    return tr,-blur(T*opacity)/tr,shift,width


def predict(t,m,c,frames,basis,oh):
    v,x,y = [frames[f"{c}{m}_{t}_{k}"] for k in ("v","earth","residual")]
    w,_,_,model,_,_,rv = read_order(c,m)
    f = np.interp(t*np.exp(v/C)*(1+rv/C),w,model)
    earth = C*np.expm1(x/C+np.log1p(rv/C))
    def sample(z):
        return np.stack([np.interp(earth,V,row) for row in z],axis=-1)
    tr,col,shift,width = basis
    trans = np.interp(earth,V,tr)
    n = len(GASES)-1
    lines = C*np.log(oh[:,0]/(1.e4*t))
    select = abs(lines)<190
    sigma = fwhm(t)/2.35482
    emission = np.exp(-.5*((V[:,None]-lines[select])/sigma)**2)@(oh[select,1]/1000.)
    light = np.interp(earth,V,emission)/trans.clip(.3)
    grad = sigma**2*np.gradient(f,axis=1)/np.gradient(x,axis=1)
    a = np.zeros((*v.shape,n+1,len(MODES)))
    for j,k in enumerate([*VMR]):
        a[:,:,j,j] = f*np.interp(earth,V,col[j])
    d = sample(shift)
    a[:,:,:n,MODES.index("shift")] = f[:,:,None]*d
    a[:,:,:n,MODES.index("width")] = f[:,:,None]*sample(width)
    a[:,:,:n,MODES.index("product")] = grad[:,:,None]*d
    a[:,:,n,MODES.index("OH")] = light
    mask = (abs(v)<=35)&np.isfinite(y)&(abs(y)<.4)&(trans>.35)
    return v,y,a,mask,trans


def compare(day,grid,obs,pred,names=GASES):
    # Equal-weight nights. Subtract a static stellar spectrum and a nightly
    # constant from every prediction in the same way as from the observations.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        y = np.array([np.nanmean(np.concatenate([obs[i],pred[i]],axis=-1),axis=0) for i in day])
        diff = y-np.nanmean(y,axis=0)
        diff[:,np.isfinite(y[:,:,0]).sum(axis=0)<10] = np.nan
        diff -= np.nanmean(diff,axis=1,keepdims=True)
        core = np.nanmedian(y[:,abs(grid)<=6],axis=1)
        avg = np.nanmedian(core,axis=0)
    r = diff[:,:,0]
    g = diff[:,:,1:]
    residual = r-g.sum(axis=-1)
    power = np.nansum(r*r)
    if power==0:
        return {}
    gain = lambda x:1.-np.nansum(x*x)/power
    full = gain(residual)
    row = dict(r2=full,energy=power,observed=avg[0],nights=np.isfinite(core[:,0]).sum())
    for j,k in enumerate(names):
        row[k] = full-gain(residual+g[:,:,j])
        row["core_"+k] = avg[j+1]
    return row


def sampled(t,m,c,data,basis,oh,support=None):
    v,y,a,mask,tr = predict(t,m,c,data,basis,oh)
    if support is not None:
        mask = support
    grid = np.arange(-34,35,2)
    obs = np.empty((len(y),len(grid),1))
    design = np.empty((len(y),len(grid),len(GASES),len(MODES)))
    for i,u in enumerate(v):
        j = np.searchsorted(u,grid).clip(1,len(u)-1)
        hit = (u[j]>=grid)&(u[j-1]<=grid)&mask[i,j-1]&mask[i,j]
        alpha = (grid-u[j-1])/(u[j]-u[j-1])
        obs[i,:,0] = np.where(hit,y[i,j-1]*(1.-alpha)+y[i,j]*alpha,np.nan)
        design[i] = a[i,j-1]*(1.-alpha[:,None,None])+a[i,j]*alpha[:,None,None]
        design[i,~hit] = np.nan
    return grid,obs,design


def run(t,m,c,data,table,basis,oh,random):
    grid,obs,design = sampled(t,m,c,data,basis,oh)
    groups = [data["day"]==n for n in np.unique(data["day"])]
    rows,profiles = [],[]
    for source in "AB":
        d = table[(table.order==m)&(table.component==source)]
        np.testing.assert_allclose(d.bvc,data["bvc"],atol=.00001)
        beta = d[MODES].to_numpy()
        pred = np.einsum("ijkl,il->ijk",design,beta)
        key = dict(component=c,order=m,target=t,training=source)
        row = dict(**key,**compare(groups,grid,obs,pred))
        if source!=c:
            # Permute whole nights by replacing each exposure with the assigned
            # night's mean. Compare to the real night means on the same scale.
            means = np.array([beta[k].mean(axis=0) for k in groups])
            idx = np.argmax(np.stack(groups),axis=0)
            def score(p):
                p0 = np.einsum("ijkl,il->ijk",design,p[idx])
                return compare(groups,grid,obs,p0)["r2"]
            value = score(means)
            null = np.array([score(random.permutation(means)) for _ in range(99)])
            row.update(night_r2=value,tail=(1+(null>=value).sum())/100.,null95=np.percentile(null,95))
        rows.append(row)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            yy = np.array([np.nanmean(obs[k,:,0],axis=0) for k in groups])
            pp = np.array([np.nanmean(pred[k].sum(axis=-1),axis=0) for k in groups])
            profiles.append(pd.DataFrame(dict(**key,v=grid,count=np.isfinite(yy).sum(axis=0),
                    observed=np.nanmedian(yy,axis=0),sky=np.nanmedian(pp,axis=0),
                    remaining=np.nanmedian(yy-pp,axis=0))))
    return rows,profiles


if __name__=="__main__":
    targets = pd.read_csv("mceg/evidence/open.csv")
    pairs = list(zip(targets.order,targets.target))+OVERLAP+CHECKS
    data = np.load("data/native.npz")
    table = pd.read_csv("mceg/evidence/foreground_fit.csv")
    oh = np.loadtxt("data/rousselot.dat")
    atmosphere = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(s,atmosphere) for s in VMR]
    random = np.random.default_rng(20261221)
    rows,profiles = [],[]
    for m,t in pairs:
        basis = derivatives(t,params)
        for c in "AB":
            result,profile = run(t,m,c,data,table,basis,oh,random)
            rows.extend(result)
            profiles.extend(profile)
        print(m,t,flush=True)
    pd.DataFrame(rows).to_csv("sky_gases.csv",index=False,float_format="%.9g")
    pd.concat(profiles).to_csv("sky_profiles.csv",index=False,float_format="%.9g")
