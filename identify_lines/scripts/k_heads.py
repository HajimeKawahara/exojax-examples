"""Test common CO, methane, limb and water changes at the K-band heads."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from check_atlas import C,read_order
from disk import SOURCE,integrate,rings
from exojax.postproc.limb_darkening import ld_kipping
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.rt.emis import ArtEmisPure
from exojax.utils.information import orthramp
from model import whitening
from profiles import control,fwhm

SITES = {76:[2.34465,2.34201,2.352295,2.352876],77:[2.32392,2.32248,2.323068,2.29393],
         78:[2.29338,2.29393],79:[2.25475,2.24378]}


def spectra(z,c,m):
    rotation,a,b = SOURCE[c][-3:]
    x,t = z["grid"],z["temp"]
    step = C*np.log(x[1]/x[0])
    art = ArtEmisPure(.003,40.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,step,rotation)
    tau = sum(z[k] for k in ("cia","cloud","water","co","ch4","hf","nh3"))
    def source(depth):
        assert depth.min()>=-1.e-7
        return np.asarray(art.run_intensity(depth.clip(0.),t))
    intensity = source(tau)
    flux = (2*art.mus*art.weights)@intensity
    np.testing.assert_allclose(flux,np.asarray(art.run(tau,t)),rtol=1.e-9)
    model = integrate(intensity,kernel)
    scale = np.quantile(model,.8)
    v = np.arange(-int(50./step),int(50./step)+1)*step
    variants = dict(disk=model,quadratic=convolve_rigid_rotation(flux,v,rotation,*ld_kipping(a,b)),
                    uniform=convolve_rigid_rotation(flux,v,rotation),
                    atlas_spin=convolve_rigid_rotation(flux,v,read_order(c,m)[5]))
    changes = dict(no_high=-z["high"],half_high=-.5*z["high"],half_co=-.5*z["co"],
            co_narrow=z["co_narrow"]-z["co"],co_wide=z["co_wide"]-z["co"],
            reference_column=z["co_old"]-z["co"],iso=z["13C-16O"]+z["12C-18O"]+z["12C-17O"],
            no_nh3=-z["nh3"],no_ch4=-z["ch4"],twice_ch4=z["ch4"],
            narrow_water=z["branch_narrow"]-z["branch"],half_water=-.5*z["branch"])
    for name,dtau in changes.items():
        variants[name] = integrate(source(tau+dtau),kernel)
    return C*np.log(1.e4/x[::-1]),{k:np.asarray(f[::-1])/scale for k,f in variants.items()}


def calibrate(x,y,sigma,train,grid,flux,width,contrast):
    step = grid[1]-grid[0]
    g = gaussian_filter1d(flux,width/(2.35482*step))
    t = (x-x.mean())/np.ptp(x)
    def model(p):
        f = np.interp(x-p[0],grid,g)
        return np.exp(p[1]+p[2]*t+p[3]*t**2)*(1+(p[4] if contrast else 1.)*(f-1.))
    def objective(p):
        return np.r_[((y-model(p))/sigma)[train],p[0]/1.5,p[2:4]/.3,(p[4:]-1.)/.15]
    p = [0.,0.,0.,0.,1.]
    bounds = [[-4.,-2.,-1.,-1.,.5],[4.,2.,1.,1.,1.5]]
    n = 4+int(contrast)
    fit = least_squares(objective,p[:n],loss="soft_l1",bounds=[b[:n] for b in bounds])
    assert fit.success
    return model(fit.x),dict(rv=fit.x[0],contrast=fit.x[-1] if contrast else 1.,
                              bound=abs(fit.active_mask).sum(),loss=fit.cost)


def score(c,m,grid,library,contrast):
    w,y,e,ref,good,_,rv = read_order(c,m)
    x = C*np.log(w/(1+rv/C))
    sigma = np.hypot(e,.016 if c=="A" else .014)
    train = good&(w>w[0]+.001)&(w<w[-1]-.001)
    centers = np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,SITES[m]]
    for t in centers:
        train &= abs(x-C*np.log(t))>110.
    pub,_ = control(w,y,sigma,ref,train)
    whiten,_ = whitening(y-pub,sigma,train)
    key = dict(component=c,order=m,free=contrast)
    fits,scores,samples = [],[],[]
    f = {}
    for name,z in library.items():
        p,diag = calibrate(x,y,sigma,train,grid,z,fwhm(w.mean()),contrast)
        f[name] = p
        fits.append(dict(**key,variant=name,n=train.sum(),rms=np.std((y-p)[train]),
                         atlas=np.std((y-pub)[train]),**diag))
    base = f["disk"]
    change = np.column_stack([q-base for q in f.values()])
    for t in SITES[m]:
        v = x-C*np.log(t)
        keep = good&(abs(v)<50.)
        core = keep&(abs(v)<6.)
        if keep.sum()<10:
            continue
        row = dict(**key,target=t)
        samples.append(pd.DataFrame(dict(**row,v=v[keep],y=y[keep],ref=pub[keep],
                       **{k:a[keep] for k,a in f.items()})))
        white = whiten(keep)
        def center(a):
            return a[core].mean() if core.any() else np.nan
        j = np.column_stack([base,base*v/50.,np.gradient(base,v)])
        g = white(change)
        a = white(y-base)
        result = orthramp(a,white(j),g,np.ones(len(a)))
        q,h = [np.asarray(result[k]) for k in ("q","score")]
        scores.append(pd.DataFrame(dict(**row,variant=list(f),pixels=len(a),central=core.sum(),
                       atlas=center(y-pub),disk=center(y-base),delta=[center(g) for g in change.T],
                       fixed=2*a@g-(g*g).sum(0),q=q,projected=2*h-q,
                       rms=np.std(y[keep]-base[keep]))))
    return pd.DataFrame(fits),pd.concat(scores),pd.concat(samples)


if __name__=="__main__":
    name,prefix,order = sys.argv[1:]
    m = int(order)
    results = []
    for c in "AB":
        grid,f = spectra(dict(np.load(f"data/{prefix}_{c}.npz")),c,m)
        np.savez_compressed(f"{name}_{c}.npz",grid=grid,**f)
        for free in (False,True):
            results.append(score(c,m,grid,f,free))
        print(c,m,flush=True)
    for k,rows in zip(("fits","scores","samples"),zip(*results)):
        pd.concat(rows).to_csv(name+"_"+k+".csv",index=False,float_format="%.11g")
