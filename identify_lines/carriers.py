"""Transfer optically thin line templates from off-target controls to A and B."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy.special import voigt_profile

from check_atlas import C, read_order
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.utils.information import orthramp_gaussian
from frames import OVERLAP
from inventory import COLUMN, TEMPS
from joint import sky_modes
from profiles import fwhm, modes, velocity
from telluric import VMR, column_templates, parameters
from validate import controls

E = "mceg/evidence/"
KNOWN = ["CO","CH4","NH3","FeH","H2","H2S"]
DV = .5
VEL = np.arange(-160.,160.+DV,DV)


def library(sources):
    records,lines = [],[]
    for source in sources:
        d = pd.read_csv(E+source+"_counts.csv")
        with np.load("data/"+source+".npz") as packed:
            for j,z in d.iterrows():
                if str(j) in packed:
                    lines.append(packed[str(j)])
                    records.append(z.to_dict()|dict(library=source))
    return pd.DataFrame(records),lines


def templates(o,rot,meta,lines):
    w = o.wave/(1+o.rv/C)
    v = C*np.log(w/w[0])
    grid = np.arange(-165.,v[-1]+166.,DV)
    nu = 1.e4/w[0]
    edge = nu*np.exp(-grid[[-1,0]]/C)
    out = np.zeros((len(w),len(meta),len(TEMPS)))
    for row,table in zip(meta.itertuples(),lines):
        l,r = np.searchsorted(table[:,0],edge)
        if r<=l:
            continue
        block = table[l:r]
        x = (C*np.log(nu/block[:,0])-grid[0])/DV
        j = np.floor(x).astype(int)
        q = x-j
        # Ten bars of gas, twice the solar limiting element, all in this species.
        # The fitted factor below can be orders of magnitude smaller.
        a = 10.*row.cap*COLUMN*C/block[:,0]/DV
        hwhm = .04*C/nu
        for k,t in enumerate(TEMPS):
            weights = a*block[:,k+1]
            peaks = np.bincount(j,weights*(1-q),len(grid))+np.bincount(j+1,weights*q,len(grid))
            sigma = np.sqrt((fwhm(w.mean())/2.35482)**2+.00831446*t/row.mass)
            kernel = np.asarray(convolve_rigid_rotation(voigt_profile(VEL,sigma,hwhm),VEL,rot))
            prof = fftconvolve(peaks[:len(grid)],kernel/kernel.sum(),mode="same")
            out[:,row.Index,k] = np.interp(v,grid,np.maximum(prof,0.))
    return -o.ref[:,None]*out.reshape(len(v),-1)


def train(o,g):
    whiten = o.whiten(o.keep)
    q,_ = np.linalg.qr(whiten(modes(C*np.log(o.wave),o.ref)))
    a = whiten(g)
    a -= q@(q.T@a)
    return (a*a).sum(axis=0),whiten(o.r)@a


def test(o,g,t,site,sky):
    v = velocity(o.wave,t,o.rv)
    use = o.good&(abs(v)<=50.)
    assert use.sum()>=8
    transform = o.whiten(use)
    def array(x):
        return np.pad(transform(x),((0,96-use.sum()),(0,0)))
    trans,s = sky_modes(o,t,*sky)
    f = o.ref[:,None]
    # Allow imperfect strengths of the existing constituents, including water.
    other = np.column_stack([np.interp(v,site.v,site[k]) for k in ["H2O",*KNOWN]])
    nuisance = np.column_stack([s,.20*f*other])
    free = f*np.column_stack([np.ones_like(v),v/50])
    fit = orthramp_gaussian(array(o.r[:,None])[:,0],array(free),array(g),
                             np.ones(96),gaussian_modes=array(nuisance))
    q,h = [np.asarray(fit[k]) for k in ("q","score")]
    return dict(q=q,h=h,n=use.sum(),clear=(use&(trans>=.85)).sum(),
                peak=np.abs(g[use]).max(axis=0))


def gain(df,amp):
    return amp*(2*df.h-amp*df.q)


def run(sources):
    targets = pd.read_csv(E+"open.csv")
    pairs = list(zip(targets.order,targets.target))+OVERLAP
    centers = pd.read_csv("table4.csv").rest_um
    profiles = pd.read_csv(E+"constituent_profiles.csv")
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        bvc = np.loadtxt(archive.open("each_epoch_spectra/BVCs.txt"))
    atm = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(k,atm) for k in VMR]
    sky = {t:(*column_templates(t,params),bvc) for t in targets.target}
    meta,lines = library(sources)
    index = np.repeat(np.arange(len(meta)),len(TEMPS))
    temp = np.tile(TEMPS,len(meta))
    sample = meta.iloc[index].reset_index(drop=True).assign(temp=temp)
    sample = sample[["library","gas","iso","source","cap","rainout","temp"]]
    result = []
    for c in "AB":
        total = np.zeros((2,len(index)))
        controls_by_order = {}
        tests = {}
        for m in sorted(set(k for k,t in pairs)):
            o = controls(c,m,centers)
            g = templates(o,read_order(c,m)[5],meta,lines)
            co = np.array(train(o,g))
            controls_by_order[m] = co
            total += co
            for k,t in pairs:
                if k!=m:
                    continue
                s = profiles[(profiles.component==c)&(profiles.order==m)&(profiles.target==t)]
                tests[m,t] = test(o,g,t,s,sky[t])
            print(c,m,len(meta),flush=True)
        for (m,t),values in tests.items():
            a = sample.assign(component=c,order=m,target=t,**values)
            a["need"] = a.h/a.q.clip(lower=1.e-18)
            a["max_gain"] = gain(a,a.need.clip(0.,1.))
            a["remove"] = gain(a,a.need.clip(-1.,0.)).where(a.gas.isin(KNOWN))
            a["rain"] = gain(a,np.minimum(a.need.clip(0.,1.),a.rainout/a.cap))
            for name,(q,h) in [("local",controls_by_order[m]),("other",total-controls_by_order[m])]:
                alpha = np.clip(h/q.clip(1.e-18),-1.,1.)
                a[name+"_fraction"] = alpha
                a[name+"_norm"] = np.sqrt(q.clip(0.))
                a[name+"_gain"] = gain(a,np.where(a.gas.isin(KNOWN),alpha,np.maximum(alpha,0.)))
            result.append(a)
    return pd.concat(result,ignore_index=True)


if __name__=="__main__":
    out,*sources = sys.argv[1:]
    data = run(sources)
    data.to_csv(out+".csv",index=False,float_format="%.10g")
