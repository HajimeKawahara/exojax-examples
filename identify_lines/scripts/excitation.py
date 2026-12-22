"""Predict a held-out absorption using lower-state energy groups in control lines."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from thermal_sequence import C,E,STEP,data,kernel,model,orthramp_gaussian
from trace_opacity import absorption,read


def groups(m,temp):
    o,fixed,gases,edits = model(m,temp)
    assert list(gases)[:2]==["h2o","ch4"]
    gases["ch4"] = gases["ch4"]+edits["MM"][1]
    lines = read("CH4",o.grid)
    cold = 5.e-6*absorption(o,"CH4",lines[lines.el<1500.])
    parts = dict(hot=2*edits["hot_strong"][1],cold=cold)
    for key,g in [("hot","h2o"),("cold","ch4")]:
        excess = np.maximum(parts[key]-gases[g],0.)
        ref = fixed+sum(gases.values())
        assert abs(o.emit(ref+excess)/o.emit(ref)-1).max()<.001
        parts[key] = np.minimum(parts[key],gases[g])
    return o,fixed,gases,parts


def predict(bank,site,args,guard):
    o,fixed,gases,parts = bank
    name,x,y,good,spin,width,fold = args
    grid = C*np.log(1.e4/o.grid[::-1])
    k = gaussian_filter1d(kernel(float(spin)),width/STEP/2.35482)
    use = good&(y>0)&np.isfinite(y)&(x>grid[0]+105.)&(x<grid[-1]-105.)
    x,y = x[use],np.log(y[use])
    y -= np.median(y)
    v = x-C*np.log(site.target)
    train = (abs(x[:,None]-C*np.log(guard))>100.).all(axis=1)
    assert train.sum()==site.controls
    win = abs(v)<60
    grid_v = (np.arange(len(k))-len(k)//2)*STEP
    profile = gaussian_filter1d(k,2./STEP)/STEP
    line = np.interp(v-site.offset,grid_v,profile)
    poly = np.polynomial.legendre.legvander(2*(x-x.mean())/np.ptp(x),4)
    nominal = np.log([getattr(site,"scale_"+g) for g in gases])
    sigma = dict(h2o=.65,ch4=1.5,h2s=.55,nh3=1.4,feh=2.,co=.5)
    center = np.array([np.log(10.) if g=="feh" and fold>=0 else 0. for g in gases])
    factors = np.stack(list(gases.values()))
    alt = (np.floor(v/175.)%2).astype(bool)
    def pad(a):
        return np.pad(np.asarray(a)[win],[(0,96-win.sum()),(0,0)][:np.ndim(a)])/site.noise
    for split in [-1,0,1]:
        fit = train if split<0 else train&(alt==split)
        test = train&~fit
        inv = np.linalg.pinv(poly[fit])
        for kind in ["none","hot","cold","both"]:
            keys = list(parts) if kind=="both" else ([] if kind=="none" else [kind])
            # Each relative group strength can vary from 1/4 to 4.
            n = len(gases)
            start = np.r_[nominal,np.log(site.pc/10.),site.rv,np.log(site.contrast),np.zeros(len(keys))]
            prior = np.r_[center,np.zeros(3+len(keys))]
            scales = np.r_[[sigma[g] for g in gases],.8,1.5,.4,[.5]*len(keys)]
            bounds = np.array([dict(h2o=(-2,2),ch4=(-6,4),h2s=(-4,1),nh3=(-6,4),
                                    feh=(-5,6),co=(-2,1))[g] for g in gases]+
                              [(-2,1.4),(-7,7),(-1,1)]+[(-np.log(4.),np.log(4.))]*len(keys)).T
            def spectrum(p):
                scale = np.exp(p[:n])
                tau = fixed+np.einsum("i,ijk->jk",scale,factors)+o.bg["cloud"]/(10*np.exp(p[n]))**2
                for j,key in enumerate(keys):
                    tau += scale[int(key=="cold")]*np.expm1(p[n+3+j])*parts[key]
                f = np.log(np.convolve(o.emit(tau)[::-1],k,"same"))
                return np.interp(x-p[n+1],grid,f)*np.exp(p[n+2])
            def residual(p):
                r = y-spectrum(p)
                return r-poly@(inv@r[fit])
            def cost(p):
                return np.r_[residual(p)[fit]/.025,(p-prior)/scales]
            sol = least_squares(cost,np.clip(start,*bounds),bounds=bounds,loss="soft_l1",
                                ftol=4.e-6,max_nfev=160)
            assert sol.success, (name,split,kind)
            p = sol.x
            y0 = spectrum(p)
            r = residual(p)
            row = dict(name=name,group=site.group,order=site.order,target=site.target,temp=site.temp,
                       split=split,variant=kind,train=fit.sum(),test=test.sum(),bounds=sum(abs(sol.active_mask)),
                       hot=1.,cold=1.,h2o=np.exp(p[0]),ch4=np.exp(p[1]))
            row.update(zip(keys,np.exp(p[n+3:])))
            if test.any():
                row.update(test_mad=np.median(abs(r[test])),test_rms=np.mean(r[test]**2)**.5)
            else:
                modes = np.column_stack([.4*np.gradient(y0,v),.15*(y0-y0.mean())])
                a = orthramp_gaussian(pad(r),pad(np.column_stack([np.ones_like(v),v/60.])),
                                      pad(line[:,None]),np.ones(96),gaussian_modes=pad(modes))
                q,h = float(a["q"][0]),float(a["score"][0])
                # Compare the complete wavelength window at fixed prediction.
                if kind=="none":
                    reference = r
                change = reference-r
                b = orthramp_gaussian(pad(reference),pad(np.column_stack([np.ones_like(v),v/60.])),
                                      pad(change[:,None]),np.ones(96),gaussian_modes=pad(modes))
                row.update(area=h/q,q=q,gain=float(2*b["score"][0]-b["q"][0]))
            yield row
        print(name,split,flush=True)


if __name__=="__main__":
    tag,m,reference = sys.argv[1:]
    m = int(m)
    sample = {args[0]:args for args in data(m,reference)}
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    sites = pd.read_csv(E/"thermal_selected.csv").query("order==@m and usable")
    assert sites.name.is_unique
    rows = []
    for temp,d in sites.groupby("temp"):
        bank = groups(m,temp)
        for r in d.itertuples():
            rows.extend(predict(bank,r,sample[r.name],guard))
    pd.DataFrame(rows).to_csv(tag+".csv",index=False,float_format="%.10g")
