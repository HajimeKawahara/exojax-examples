"""Fit solar umbrae outside the linked windows and test their line profiles."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from exojax.utils.information import orthramp_gaussian
from r22_links import FAMILY,delta,lines
from spot_fit import C,TEMPS,deposit,train

E = Path("mceg/evidence")


def far(i):
    bands = []
    for p in sorted(Path("data").glob("irsp0*")):
        start = int(p.name[4:])
        scale = np.fromstring(p.open().readline(),sep=" ")
        v = np.loadtxt(p,skiprows=1)
        x = v[:,0]
        v = v[:,1:]/scale
        y = v[:,i-81]
        # Flag the undocumented transmission of each separate umbra using
        # the supplied reference intensity as a common quality proxy.
        good = (v[:,2]>.5)&(y>.4)&(y<1.25)
        bands.append(np.column_stack([x,y,good])[(x>=start)&(x<start+6)])
    x,y,ok = np.vstack(bands).T
    assert (np.diff(x)>0.).all()
    return x,y,ok.astype(bool)


def run(b,secure):
    a = lines(b)
    shift = delta()
    near = b>=40
    if near:
        d = dict(np.load(f"data/spot{b}.npz"))
    else:
        grid = b*100+np.arange(-500,64501)/640.
        d = dict(grid=grid,**{f"weak{t}":np.zeros_like(grid) for t in TEMPS})
    if secure:
        d = dict(grid=d["grid"],**{f"weak{t}":np.zeros_like(d["grid"]) for t in TEMPS})
        a = a[(a.n>=2)&(a.err<.01)]
    a = a.assign(center=a.reference).reset_index(drop=True)
    chosen = pd.read_csv(E/"r22_lines.csv").query("block==@b and n>=2 and err<.01")
    chosen = chosen[chosen.hot>(1.e-24 if near else 4.e-23)]
    sites = a.merge(chosen[["u","l"]],how="inner")
    assert len(sites)==len(chosen)
    guard = 1.e4/np.r_[sites.reference,sites.proposed]
    if near:
        guard = np.r_[guard,pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target]
    fits,tests,images = [],[],[]
    for i in ((4,1) if near else (81,82)):
        obs = None if near else far(i)
        for t in TEMPS:
            for beta in (.35,1.):
                fit = train(b,i,t,d,a,guard,beta,obs)
                meta = fit[0]
                fits.append(meta)
                if len(fit)==1:
                    continue
                _,x,y,ok,pred,h,c,width,s = fit
                for r in sites.itertuples():
                    if not np.any(abs(x-r.reference)<.04):
                        continue
                    j, = a.index[(a.u==r.u)&(a.l==r.l)]
                    # Reuse the same grid and deposition as the control fit.
                    grid = d["grid"]
                    dx = grid[1]-grid[0]
                    center = (r.reference+r.proposed)/2
                    use = ok&(abs(x-center)<.08+5.*width)
                    key = dict(**meta,u=r.u,l=r.l,old=r.reference,new=r.proposed,
                               step=r.step,width=width,pixels=use.sum())
                    first,last = [use&(abs(x-z)<width) for z in (r.reference,r.proposed)]
                    key.update(n_old=first.sum(),n_new=last.sum())
                    if use.sum()<16 or min(first.sum(),last.sum())<2:
                        tests.append(key)
                        continue
                    xx = x[use]
                    sub = grid[abs(grid-center)<.18+11*width]
                    def profile(z):
                        q = deposit(sub,np.array([z]),np.array([s[j]]))
                        return np.interp(xx,sub,gaussian_filter1d(q,width/dx))/dx
                    line = profile(r.reference)
                    left = np.maximum(0.,h[use]-line)
                    f = pred[use]
                    total = 1.+h[use]+c[use]
                    def diff(v):
                        return f*((1.+v/total)**(-beta)-1.)
                    v = (xx-center)/(.08+5*width)
                    resid = y[use]-f
                    ctrl = np.column_stack([diff(.3*left),diff(.1*c[use]),
                              np.gradient(f,xx)*center*.4/C])
                    old = diff(-line)
                    move = diff(profile(r.proposed)-line)
                    # The internal transitions constrain spacings, not a common offset.
                    solo = int(r.u==FAMILY[0])-int(r.l==FAMILY[0])
                    tests_at = dict(remove=old,change=move,
                                    one=diff(profile(r.reference+solo*shift)-line))
                    n = len(resid)
                    def pad(y):
                        return np.pad(y,[(0,160-n),(0,0)][:y.ndim])/meta["noise"]
                    result = orthramp_gaussian(pad(resid),pad(np.column_stack([f,f*v])),
                              pad(np.column_stack(list(tests_at.values()))),np.ones(160),
                              gaussian_modes=pad(ctrl))
                    q,z = [np.asarray(result[k]) for k in ("q","score")]
                    k = abs(xx-r.proposed)<=.012
                    w = abs(xx-r.reference)<=.012
                    tests.append(dict(**key,old_depression=np.max(old),
                         new_depression=np.max(old-move),r_old=np.mean(resid[w]),r_new=np.mean(resid[k]),
                         peak=xx[k][np.argmin(y[use][k])] if k.any() else np.nan,
                         norm=np.sqrt(q[1]),**dict(zip(tests_at,2*z-q))))
                    if t==3000 and beta==.35:
                        images.append(pd.DataFrame(dict(block=b,spectrum=i,u=r.u,l=r.l,
                                  x=xx,obs=y[use],original=f,proposed=f+move,omit=f+old)))
    return fits,tests,images


if __name__=="__main__":
    name,setting,*blocks = sys.argv[1:]
    samples = [run(int(b),setting=="secure") for b in blocks]
    for tag,rows in zip(("fits","scores","profiles"),zip(*samples)):
        flat = sum(rows,[])
        d = pd.concat(flat,ignore_index=True) if tag=="profiles" else pd.DataFrame(flat)
        d.to_csv(f"{name}_{tag}.csv",index=False,float_format="%.12g")
        print(tag,len(d),flush=True)
