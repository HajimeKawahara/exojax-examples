"""Test changes in the seven published single-molecule spectra on masked windows."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear

from check_atlas import C, read_order
from exojax.utils.information import orthramp_gaussian
from frames import CHECKS, OVERLAP
from joint import sky_modes
from profiles import fwhm, velocity
from telluric import VMR, column_templates, parameters
from validate import controls

NAMES = ["H2O","CH4","CO","NH3","FeH","H2","H2S"]


def basis(o,tab):
    w = o.wave
    v = C*np.log(w)
    ix = np.searchsorted(tab[:,0],w).clip(1,len(tab)-1)
    step = C*np.log(tab[ix,0]/tab[ix-1,0])
    x = np.stack([np.interp(w,tab[:,0],np.log(z)) for z in tab[:,1:].T],axis=1)
    # High-pass both sides. Fit the single-molecule contrast coefficients
    # only to the published best fit on controls. Their sum is approximate.
    z = np.column_stack([x,np.log(o.ref.clip(.04))])
    z -= gaussian_filter1d(z,50/np.median(np.diff(v)),axis=0)
    use = (step<4.)&o.keep&(o.ref>.1)
    a,y = z[use,:-1],z[use,-1]
    scale = lsq_linear(np.vstack([a,.15*np.eye(len(NAMES))]),np.r_[y,np.full(len(NAMES),.075)],
                       bounds=(0.,1.5)).x
    t = z[:,:-1]
    er = np.std(y-a@scale)
    return t,scale,step,1.-(er/np.std(y))**2


def score(o,t,library,rotation,sky):
    x,scale,step,quality = library
    v = velocity(o.wave,t,o.rv)
    trans,modes = sky_modes(o,t,*sky)
    mask = o.good&(abs(v)<=55)&(step<4)
    if mask.sum()<12:
        return [],None
    f = o.ref[:,None]
    s2 = (fwhm(t)/2.35482)**2+rotation**2/4
    # The signs correspond to adding absorption, moving it redward, and
    # increasing the effective velocity width by ten percent.
    dx = np.gradient(x,v,axis=0)
    g = np.column_stack([x,-dx,.1*s2*np.gradient(dx,v,axis=0)])*f*np.tile(scale,3)
    whiten = o.whiten(mask)
    def pad(a):
        b = whiten(a)
        return np.pad(b,((0,96-len(b)),(0,0)))
    noise = np.column_stack([modes,.3*g[:,:len(NAMES)]])
    out = orthramp_gaussian(pad(o.r[:,None])[:,0],pad(f*np.column_stack([np.ones_like(v),v/50])),
                             pad(g),np.ones(96),gaussian_modes=pad(noise))
    q,h = [np.asarray(out[k]) for k in ("q","score")]
    # Finite diagnostic changes, with signed amplitudes in the tabulated units.
    limits = np.repeat([1.,3.,2.],len(NAMES))
    amp = np.clip(h/q.clip(1.e-18),-limits,limits)
    gains = 2*amp*h-amp**2*q
    rows = []
    core = mask&(abs(v)<6)
    for j,name in enumerate(NAMES):
        row = dict(gas=name,scale=scale[j],model_r2=quality,pixels=mask.sum(),core=core.sum(),
                   single=-x[core,j].mean() if core.any() else np.nan,
                   observed=o.r[core].mean() if core.any() else np.nan)
        for i,k in enumerate(("add","red","wider")):
            key = j+i*len(NAMES)
            row[k] = amp[key]
            row[k+"_gain"] = gains[key]
            row[k+"_norm"] = np.sqrt(max(q[key],0.))
        rows.append(row)
    samples = pd.DataFrame(x[mask],columns=NAMES).assign(v=v[mask],r=o.r[mask],ref=o.ref[mask],
                                                        trans=trans[mask])
    return rows,samples


if __name__=="__main__":
    targets = pd.read_csv("mceg/evidence/open.csv")
    pairs = list(zip(targets.order,targets.target))+OVERLAP+CHECKS
    centers = pd.read_csv("table4.csv").rest_um
    atm = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(s,atm) for s in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        bvc = np.loadtxt(archive.open("each_epoch_spectra/BVCs.txt"))
    tables = {c:np.loadtxt(f"data/fig{i}_panel_b_single_molecule_spectra.txt") for i,c in enumerate("AB",6)}
    fits,samples = [],[]
    for m,t in pairs:
        sky = *column_templates(t,params),bvc
        for c in "AB":
            o = controls(c,m,centers)
            rows,s = score(o,t,basis(o,tables[c]),read_order(c,m)[5],sky)
            if rows:
                key = dict(component=c,order=m,target=t)
                fits.extend(dict(**key,**r) for r in rows)
                samples.append(s.assign(**key))
        print(m,t,len(fits),flush=True)
    pd.DataFrame(fits).to_csv("constituent.csv",index=False,float_format="%.9g")
    pd.concat(samples).to_csv("constituent_profiles.csv",index=False,float_format="%.9g")
