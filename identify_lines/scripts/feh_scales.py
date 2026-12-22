"""Compare the FeH velocity and scale with other absorption in order 110."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear

from analog_velocity import STEP,kernel,spectra
from check_atlas import C,read_order
from exojax.utils.information import orthramp
from profiles import fwhm
from source_library import FEH_AIR

TARGET = 1.62739
REFS = np.array([np.mean(FEH_AIR[:2]),*FEH_AIR[2:5],np.mean(FEH_AIR[-2:])])*1.0002732e-4
E = "mceg/evidence/"


def sample():
    r = pd.read_csv(E+"analog_register.csv",index_col="name")
    lsf = pd.read_csv(E+"seqFe_fits.csv").query("order==110 and method=='continuum'").set_index("name")
    for a,s in spectra():
        w,y,var,_,_,_,_,_,c = s[110]
        with np.errstate(invalid="ignore",divide="ignore"):
            q = (var>0)&(y>4*np.sqrt(var))&(c/y>.85)&(c/y<1.15)
        x = C*np.log(w)+a.BVC-r.at[a.NAME,"rv"]
        yield a.NAME,x,y,q,r.at[a.NAME,"spin"],C/lsf.at[a.NAME,"R"]
    for c in "AB":
        w,y,_,_,q,spin,rv = read_order(c,110)
        yield c,C*np.log(w/(1+rv/C)),y,q,spin,fwhm(w.mean())


def measure(bank,name,x,y,good,spin,width,curves,rows):
    grid = bank["grid"]
    use = good & (x>grid.min()+105)&(x<grid.max()-105)&(y>0)&np.isfinite(y)
    x,y = x[use],np.log(y[use])
    y -= np.median(y)
    hold = np.r_[REFS,TARGET,1.6340953]
    train = (abs(x[:,None]-C*np.log(hold))>60.).all(1)
    assert train.sum()>250
    k = gaussian_filter1d(kernel(float(spin)),width/STEP/2.35482)
    def blur(z):
        return np.convolve(z,k,"same")
    f = blur(bank["flux"])
    # Differential log depths allow each constituent its own contrast.
    # These are local approximations, especially for saturated features.
    def gain(key):
        return np.log1p(blur(bank[key])/f)
    gases = ["ch4","nh3","h2s","feh"]
    g = np.stack([-gain("no_"+s) for s in gases])
    water = np.log(f)-g.sum(axis=0)
    base = np.polynomial.legendre.legvander(2*(x-x.mean())/np.ptp(x),4)
    shifts = np.arange(-80.,81.,1.)
    for species,signal,others in [("feh",g[3],[water,*g[:3]]),("water",water,g)]:
        nuisance = np.column_stack([base,*[np.interp(x,grid,a) for a in others]])
        templates = np.stack([np.interp(x-v,grid,signal) for v in shifts],axis=1)
        Q = np.linalg.qr(nuisance[train],mode="reduced")[0]
        def project(a):
            return a[train]-Q@(Q.T@a[train])
        a,b = project(templates),project(y)
        corr = a.T@b/(np.linalg.norm(a,axis=0)*np.linalg.norm(b))
        for v,c in zip(shifts,corr):
            curves.append(dict(name=name,species=species,v=v,corr=c))
    h = np.column_stack([base,*[np.interp(x,grid,a) for a in (water,*g)]])
    limits = np.r_[np.full(5,-np.inf),np.zeros(5)]
    coef = lsq_linear(h[train],y[train],bounds=(limits,np.inf))
    assert coef.success
    residual = y-h@coef.x
    scatter = np.std(residual[train])
    for t in hold[:-1]:
        v = x-C*np.log(t)
        select = abs(v)<=40.
        if select.sum()<12:
            continue
        fixed = np.c_[np.ones(len(v)),v/40.]
        changes = {"omit_feh":-h[:,-1]*coef.x[-1]}
        if t==TARGET:
            line = np.interp(x,grid,gain("extra_feh"))*coef.x[-1]
            changes.update(double_line=line,omit_line=-line,pair=np.interp(x,grid,gain("pair"))*coef.x[-5])
        G = np.column_stack(list(changes.values()))
        size = 64
        def pad(d):
            return np.pad(d[select],[(0,size-select.sum()),(0,0)][:d.ndim])/scatter
        test = orthramp(pad(residual),pad(fixed),pad(G),np.ones(size))
        center = abs(v)<=6.
        for i,(label,delta) in enumerate(changes.items()):
            rows.append(dict(name=name,target=t,proposal=label,n=select.sum(),controls=train.sum(),
                             scatter=scatter,**dict(zip(["water",*gases],coef.x[-5:])),
                             projected=float(2*test["score"][i]-test["q"][i]),
                             norm=float(test["q"][i])**.5,
                             core=residual[center].mean() if center.any() else np.nan,
                             change=delta[center].mean() if center.any() else np.nan))


if __name__=="__main__":
    bank = dict(np.load("data/lFe_110.npz"))
    curves,rows = [],[]
    for args in sample():
        measure(bank,*args,curves,rows)
    d = pd.DataFrame(curves)
    d.to_csv("feh_velocity.csv",index=False,float_format="%.9g")
    pd.DataFrame(rows).to_csv("feh_scales.csv",index=False,float_format="%.9g")
    print(d.loc[d.groupby(["name","species"])["corr"].idxmax()].to_string(index=False))
