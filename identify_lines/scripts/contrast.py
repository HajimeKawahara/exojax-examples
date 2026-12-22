"""Test fixed line changes in simultaneous Luhman A/B flux ratios."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from check_atlas import C, read_order
from epochs import exposures
from exojax.utils.information import orthramp_gaussian
from model import whitening
from profiles import fwhm
from telluric import V, VMR, column_templates, parameters


def changes(name,c,rest):
    """Log response of a rotated column after instrumental convolution."""
    with np.load(f"data/{name}_{c}.npz") as s:
        grid = s["grid"]
        keep = abs(grid-C*np.log(rest))<170.
        x = grid[keep]
        assert len(x)>200
        sigma = fwhm(rest)/(2.35482*np.median(np.diff(x)))
        def smooth(a):
            return np.log(gaussian_filter1d(a[keep],sigma))
        base = smooth(s["flux"])
        keys = set(s.files)-{"grid","flux"}
        keys = sorted(k for k in keys if not k.startswith(("blend","pair","joint_")))
        d = {k:smooth(s["flux"]+s[k])-base for k in keys}
        if "HITEMP" in d:
            # Hargreaves is the methane source cited for the published fit.
            d["to_MM"] = -d["HITEMP"]
            d["to_MM2024"] = d["MM2024"]-d["HITEMP"]
            d["drop_HT"] = d["no_ch4"]-d["HITEMP"]
        return x,d


def initialize(m,tags,targets,gas):
    w,p,rv = [],[],[]
    for c in "AB":
        u,_,_,f,_,_,v = read_order(c,m)
        w.append(C*np.log(u))
        p.append(np.log(f))
        rv.append(C*np.log1p(v/C))
    sites = []
    for t in targets:
        trans,_ = column_templates(t,gas)
        pairs = []
        for tag in tags:
            a,b = [changes(tag,c,t) for c in "AB"]
            assert a[1].keys()==b[1].keys()
            pairs.append((tag,a,b))
        sites.append((t,trans,pairs))
    return (w,p,np.array(rv)),sites


def fit(spec,model,centers):
    """Fit the published log flux ratio on controls only."""
    x,a,ea,b,eb = spec.T
    u = C*np.log(x)
    w,p,rv = model
    pa,pb = [np.interp(u,v,f,left=np.nan,right=np.nan) for v,f in zip(w,p)]
    ok = np.isfinite([a,ea,b,eb,pa,pb]).all(axis=0)
    ok &= (a>0)&(b>0)&(ea>0)&(eb>0)&(ea<.25)&(eb<.25)
    sa,sb = np.where(ok,a,1.),np.where(ok,b,1.)
    err = np.where(ok,np.hypot(ea/sa,eb/sb),1.)
    ok &= err<.3
    y = np.log(sa/sb)-pa+pb
    off = ok&(u>u[0]+130)&(u<u[-1]-130)
    for t in centers:
        off &= abs(u-C*np.log(t)-rv.mean())>110.
    if off.sum()<100:
        return
    g = np.column_stack([-np.gradient(pa,u),np.gradient(pb,u)])
    off &= np.isfinite(g.sum(1))
    smooth = np.polynomial.legendre.legvander(2*(u-u.mean())/np.ptp(u),3)
    h = np.column_stack([smooth,pa,-pb,g])
    # Offset, colour, contrast and small independent velocity corrections.
    def loss(z):
        return np.r_[((y-h@z)/np.hypot(err,.02))[off],z[-4:]/[.12,.12,1.,1.]]
    sol = least_squares(loss,np.zeros(h.shape[1]),loss="soft_l1")
    assert sol.success
    r = y-h@sol.x
    floor = max(.012,1.4826*np.median(abs(r[off])))
    white,_ = whitening(np.where(ok,r,0.),np.hypot(err,floor),off)
    return u,ok&np.isfinite(g.sum(1)),rv+sol.x[-2:],r,g,white,floor


def test(state,site,bvc,cuts):
    u,ok,rv,r,g,white,floor = state
    t,trans,pairs = site
    x = u-C*np.log(t)
    v = x-rv[0]
    tell = np.interp(C*np.expm1(x/C-np.log1p(bvc/C)),V,trans)
    center = abs(v)<=7.
    mask = ok&(abs(v)<=55.)
    if not (mask&center).any():
        return
    keys,modes = [],[]
    for tag,(a,da),(b,db) in pairs:
        for k in da:
            modes.append(np.interp(u-rv[0],a,da[k])-np.interp(u-rv[1],b,db[k]))
            keys.append((tag,k))
    templates = np.column_stack(modes)
    for cut in cuts:
        use = mask&(tell>=cut)
        core = use&center
        if core.sum()<3 or use.sum()<22:
            continue
        transform = white(use)
        def pad(y):
            z = transform(y)
            return np.pad(z,[(0,80-len(z)),(0,0)][:z.ndim])
        # Retain the fitted velocity solution with 0.3 km/s local uncertainty.
        score = orthramp_gaussian(pad(r),pad(np.column_stack([np.ones(len(v)),v/55])),
                                  pad(templates),np.ones(80),gaussian_modes=pad(.3*g))
        q = np.asarray(score["q"])
        gain = 2*np.asarray(score["score"])-q
        meta = dict(target=t,cut=cut,n=use.sum(),core=core.sum(),residual=r[core].mean(),
                    noise=floor,edge=min(-v[0],v[-1]),rvA=rv[0],rvB=rv[1],
                    margin=min(-v[ok][0],v[ok][-1]),transmission=tell[core].mean(),bvc=bvc)
        centers = templates[core].mean(0)
        for i,(tag,k) in enumerate(keys):
            yield dict(**meta,tag=tag,key=k,prediction=centers[i],q=q[i],gain=gain[i])


def run(name,orders,cuts):
    centers = pd.read_csv("table4.csv").rest_um.unique()
    gas = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    frames = []
    with ZipFile("data/each_epoch_spectra.zip") as z:
        for spec in orders:
            m,tags,targets = spec.split("/")
            m = int(m)
            model,sites = initialize(m,tags.split(","),list(map(float,targets.split(","))),gas)
            raw,bvc,days = exposures(z,m)
            rows = []
            for a,b,day in zip(raw,bvc,days):
                state = fit(a,model,centers)
                if state is not None:
                    for site in sites:
                        rows.extend(dict(day=day,order=m,**r) for r in test(state,site,b,cuts))
            if rows:
                d = pd.DataFrame(rows).groupby(["order","target","tag","key","cut","day"])
                frames.append(d.median().assign(exposures=d.size()).reset_index())
            print(m,len(rows),flush=True)
    d = pd.concat(frames)
    d.to_csv(name+".csv",index=False,float_format="%.9g")


if __name__=="__main__":
    run(sys.argv[1],sys.argv[3:],list(map(float,sys.argv[2].split(","))))
