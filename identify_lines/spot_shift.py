"""Test predicted shifts of linked water transitions in umbral spectra."""

from functools import cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from anchors import shifts
from exojax.utils.information import orthramp_gaussian
from model import whitening
from r22_links import FAMILY,delta,lines as laboratory
from spot_fit import C,E,TEMPS,data,deposit,lines,states,strength,train

GRID = np.arange(-25,26)/50.


@cache
def old_atlas():
    # The two editions can share photons. Keep this reduction separate.
    bands = []
    for p in sorted(Path("data").glob("wn[0-9][0-9][0-9][0-9]")):
        v = np.loadtxt(p,skiprows=1)
        x,y,r = v.T
        a,b = np.fromstring(p.open().readline(),sep=" ")
        ok = (y/a>.4)&(y/a<1.2)&(r/b>.4)&(y<9.)
        start = int(p.name[2:])
        bands.append(np.column_stack([x,y/a,ok])[(x>=start)&(x<start+20)])
    x,y,ok = np.vstack(bands).T
    assert (np.diff(x)>0.).all()
    return x,y,ok.astype(bool)


def offsets():
    net,alt = shifts()
    a = net.loc[[153353,282830,289313,395436,320356,289312,401393]].to_dict()
    a.update(alt["link642"])
    a.update({227978:alt["trend"][227978],351571:-.24,276896:np.nan,401516:np.nan})
    shift = delta()
    a.update({u:net[u]+shift for u in FAMILY})
    return a


def prepare(b):
    if b==47.5:
        # Term differences can cross file edges. Join the original blocks
        # before evaluating a window centered on the 4800 boundary.
        left,a = lines(47)
        right,c = lines(48)
        d = dict(grid=left["grid"]+50.)
        for t in TEMPS:
            k = f"weak{t}"
            d[k] = sum(np.interp(d["grid"],u["grid"],u[k],left=0.,right=0.)
                       for u in (left,right))
        return d,pd.concat([a,c],ignore_index=True)
    if b!=27:
        return lines(b)
    d = laboratory(b).rename(columns={"reference":"center","n":"links"})
    x = b*100+np.arange(-2560,34561)/320.
    return dict(grid=x,**{f"weak{t}":np.zeros_like(x) for t in TEMPS}),d


def scan(r,fit,ref,du,lower,grid,whiten):
    meta,x,y,ok,pred,h,c,width,s = fit
    t = meta["temp"]
    mask = ok&(abs(x-ref)<.68)
    near = lambda z:int(sum(mask&(abs(x-z)<1.5*width)))
    tag = dict(**meta,u=r.u,l=r.l,center=ref,du=du,lower=lower,pixels=mask.sum(),
               old_core=near(ref),new_core=near(ref+du),width=width)
    if mask.sum()<30:
        return [tag],None
    dx = grid[1]-grid[0]
    sub = grid[abs(grid-ref)<1.7]
    def opacity(z):
        q = deposit(sub,np.array([z]),np.array([s[r.Index]]))
        return np.interp(x[mask],sub,gaussian_filter1d(q,width/dx))/dx
    f = pred[mask]
    wet = np.maximum(h[mask]-opacity(r.center),0.)
    g = 1.+wet+c[mask]
    baseline = f*(g/(1.+h[mask]+c[mask]))**(-meta["beta"])
    def response(v):
        return baseline*((1.+v/g)**(-meta["beta"])-1.)
    v = (x[mask]-ref)/.68
    # Infer the line from an omission model and carry the actual gaps.
    nuisance = np.column_stack([response(.2*wet),response(.2*c[mask]),
                                 .4*np.gradient(baseline,x[mask])*ref/C])
    changes = np.r_[GRID,du if np.isfinite(du) else 0.]
    modes = np.column_stack([response(opacity(ref+z)) for z in changes])
    white = whiten(mask)
    def pad(a):
        all_pixels = np.zeros((len(x),*a.shape[1:]))
        all_pixels[mask] = a
        return np.pad(white(all_pixels),[(0,160-mask.sum()),(0,0)][:a.ndim])
    scores = orthramp_gaussian(pad(y[mask]-baseline),pad(np.column_stack([baseline,v*baseline])),
                                pad(modes),np.ones(160),gaussian_modes=pad(nuisance))
    h0,q = [np.asarray(scores[k]) for k in ("score","q")]
    k = len(GRID)//2
    rows = [dict(**tag,trial=z,core=near(ref+z),fixed=j==len(GRID),q=q[j],gain=2*h0[j]-q[j])
            for j,z in enumerate(changes) if (j<len(GRID) or np.isfinite(du))]
    best = np.argmax(np.where([near(ref+z)>=3 for z in GRID],(2*h0-q)[:-1],-np.inf))
    sample = None
    if t==3000 and meta["beta"]==.35:
        sample = pd.DataFrame(dict(u=r.u,l=r.l,spectrum=meta["spectrum"],x=x[mask],y=y[mask],
                    omit=baseline,old=baseline+modes[:,k],peak=baseline+modes[:,best],
                    proposed=baseline+modes[:,-1] if np.isfinite(du) else np.nan))
    return rows,sample


def run(b,temps):
    d,a = prepare(b)
    z = states()
    shift = offsets()
    keep = a.u.isin(shift)&(strength(a,3000)>4.e-24)
    primary = a.u.isin(FAMILY)&(a.el<10200)&(strength(a,3000)>1.e-24)
    wanted = a[(keep&~a.u.isin(FAMILY))|primary]
    if b==47.5:
        wanted = wanted[wanted.nu.between(4799.,4802.)]
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,
                     pd.read_csv("anchors.csv").target,1.e4/wanted.nu])
    scores,profiles,fits = [],[],[]
    for i in ([92] if b==27 else [92,4,1]):
        obs = old_atlas() if i==92 else data(i)
        for t in temps:
            fit = train(b,i,t,d,a,guard,.35,obs)
            meta = fit[0]
            fits.append(meta)
            if len(fit)==1:
                continue
            _,x,y,ok,model,*_ = fit
            ctrl = ok.copy()
            for w in guard:
                ctrl &= abs(C*np.log(x*w/1.e4))>90.
            white,_ = whitening(y-model,np.full(len(x),meta["noise"]),ctrl)
            for r in wanted.itertuples():
                lower = z["werr"][r.l]<.02
                el = z["w24"][r.l] if lower else z["pok"][r.l]
                ref = z["pok"][r.u]-el
                rows,img = scan(r,fit,ref,shift[r.u],lower,d["grid"],white)
                scores.extend(rows)
                if img is not None:
                    profiles.append(img)
    print(b,len(scores),len(profiles),len(fits),flush=True)
    return scores,profiles,fits


if __name__=="__main__":
    name,temps,*blocks = sys.argv[1:]
    output = [run(float(b),list(map(int,temps.split(",")))) for b in blocks]
    for tag,records in zip(("scores","profiles","fits"),zip(*output)):
        a = sum(records,[])
        df = pd.concat(a,ignore_index=True) if tag=="profiles" else pd.DataFrame(a)
        df.to_csv(f"{name}_{tag}.csv",index=False,float_format="%.11g")
