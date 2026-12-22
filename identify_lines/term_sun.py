"""Test frozen term predictions in the 1992 and 1994 solar atlases."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from exojax.utils.information import orthramp_gaussian
from model import whitening
from r22_links import lines,strength
from r22_sun import far
from spot_fit import C,E,TEMPS,deposit,train
from spot_shift import old_atlas


def test(r,fit,grid,white):
    meta,x,y,ok,f,h,c,width,_ = fit
    old,new = r.old,r.new
    center = (new+old)/2.
    span = abs(new-old)/2.+.055+5.*width
    use = ok&(abs(x-center)<span)
    core = lambda nu:int(np.sum(use&(abs(x-nu)<1.5*width)))
    row = dict(**meta,level=r.level,u=r.u,l=r.l,step=r.step,old=old,new=new,
               pixels=use.sum(),width=width,core_old=core(old),core_new=core(new))
    if use.sum()<18 or min(core(old),core(new))<2:
        return row,None
    xx = x[use]
    total = 1.+h[use]+c[use]
    def diff(tau):
        return f[use]*((1.+tau/total)**(-meta["beta"])-1.)
    # All tested lines were removed before training.
    a = r.power*1.e20*np.exp(meta["wet"])
    dx = grid[1]-grid[0]
    local = grid[abs(grid-center)<span+8.*width]
    def add(z):
        s = deposit(local,np.array([z]),np.array([a]))
        return diff(np.interp(xx,local,gaussian_filter1d(s,width/dx))/dx)
    scan = new+r.step*np.arange(-10,11)*.003
    modes = np.column_stack([add(z) for z in np.r_[old,r.nu,scan]])
    index = np.flatnonzero(use)
    k = white(use)
    def pad(v):
        full = np.zeros((len(x),*v.shape[1:]))
        full[index] = v
        return np.pad(k(full),[(0,320-len(xx)),(0,0)][:v.ndim])
    base = np.column_stack([f[use],f[use]*(xx-center)/span])
    g = np.column_stack([diff(.25*h[use]),diff(.15*c[use]),np.gradient(f[use],xx)*center*.4/C])
    a = orthramp_gaussian(pad(y[use]-f[use]),pad(base),pad(modes),np.ones(320),gaussian_modes=pad(g))
    q,s = [np.asarray(a[k]) for k in ("q","score")]
    gain = 2.*s-q
    best = np.argmax(np.where([core(z)>=2 for z in scan],gain[2:],-np.inf))
    row.update(lower=gain[0],pok=gain[1],proposed=gain[12],offset=(scan[best]-new)*r.step,
               peak=gain[best+2],norm=np.sqrt(q[12]),depth=-modes[:,12].min())
    sample = None
    if meta["temp"]==3000 and meta["beta"]==.35:
        sample = pd.DataFrame(dict(spectrum=meta["spectrum"],level=r.level,u=r.u,l=r.l,
            x=xx,y=y[use],omit=f[use],old=f[use]+modes[:,0],proposed=f[use]+modes[:,12]))
    return row,sample


def run(b,secure,results):
    bg = lines(b)
    chosen = pd.read_csv(E/"termFar.csv").query("block==@b")
    data = bg.merge(chosen[["u","l","level","old","new","step"]],on=["u","l"],suffixes=("_other",""))
    assert len(data)==len(chosen)
    bg = bg[~bg.u.isin(data.level)&~bg.l.isin(data.level)]
    if secure:
        bg = bg[(bg.n>=2)&(bg.err<.01)]
    bg = bg.assign(center=bg.reference).reset_index(drop=True)
    guards = 1.e4/np.r_[data.nu,data.old,data.new]
    dx = 640. if b<20 else 320.
    x = b*100+np.arange(-dx,101*dx)/dx
    mesh = dict(grid=x,**{f"weak{t}":np.zeros_like(x) for t in TEMPS})
    for i in ([81,82] if b<20 else [92]):
        obs = far(i) if b<20 else old_atlas()
        for t in TEMPS:
            data["power"] = strength(data,t)
            for beta in (.35,1.):
                fit = train(b,i,t,mesh,bg,guards,beta,obs)
                meta = fit[0]
                results[0].append(meta)
                if len(fit)==1:
                    continue
                _,z,y,ok,pred,*_ = fit
                control = ok.copy()
                for w in guards:
                    control &= abs(C*np.log(z*w/1.e4))>90.
                white,_ = whitening(y-pred,np.full(len(y),meta["noise"]),control)
                for r in data.itertuples():
                    row,pic = test(r,fit,x,white)
                    results[1].append(row)
                    if pic is not None:
                        results[2].append(pic)
        print(b,i,len(results[1]),flush=True)


if __name__=="__main__":
    name,setting = sys.argv[1:]
    result = [],[],[]
    for b in (7,8,9,27,31):
        run(b,setting=="secure",result)
    for tag,items in zip(["fits","scores","profiles"],result):
        d = pd.concat(items,ignore_index=True) if tag=="profiles" else pd.DataFrame(items)
        d.to_csv(name+"_"+tag+".csv",index=False,float_format="%.11g")
