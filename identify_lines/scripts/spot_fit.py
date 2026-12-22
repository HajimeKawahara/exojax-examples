"""Fit a local H2O and CO scale outside the test regions of each FTS spectrum."""

from functools import cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from catalog import CO,carbon_monoxide,states
from check_atlas import C
from exojax.database.core.broadening import doppler_sigma
from exojax.utils.information import orthramp_gaussian
from spot_water import BASE,TEMPS,deposit,partition,strengths
from sunspot import atlas

E = Path("mceg/evidence")
PIVOT = {345485,46100,142545,332916,276896,158572,245980,395461,519671,320534,
         376904,363984,289313,282830,351571,153353,245878,227978,215550}


def lines(block):
    z = states()
    d = dict(np.load(f"data/spot{block}.npz"))
    u,l = d["u"],d["l"]
    nu = z["pok"][u]-z["pok"][l]
    err = np.hypot(z["werr"][u],z["werr"][l])
    n = np.minimum(z["nlab"][u],z["nlab"][l])
    use = (err<.01)&(n>=2)
    obs = np.where(use,z["w24"][u]-z["w24"][l],nu)
    a = pd.DataFrame(dict(u=u,l=l,A=d["A"],nu=nu,center=obs,err=err,links=n,
                          el=z["pok"][l],g=z["g"][u]))
    a["S"] = strength(a,1500)
    return d,a


def strength(d,t,base=BASE):
    return strengths(t,d.A.values,d.g.values,d.nu.values,d.el.values,partition(base))


def identify(a,sites):
    guards = pd.read_csv("table4.csv").rest_um.to_list()+pd.read_csv("anchors.csv").target.to_list()
    keep = np.ones(len(a),bool)
    pick = np.zeros(len(a),int)
    for t in guards:
        keep &= abs(C*np.log(a.center*t/1.e4))>90.
    for row in sites.itertuples():
        near = a[abs(C*np.log(a.nu*row.target/1.e4))<55.]
        if near.empty:
            continue
        pivot = near[near.u.isin(PIVOT)]
        ids = near.nlargest(6,"S").index.union(pivot.index)
        for i in ids:
            if not pick[i] or abs(a.at[i,"nu"]-1.e4/row.target)<abs(a.at[i,"nu"]-1.e4/sites.at[pick[i],"target"]):
                pick[i] = row.region
    a["region"],a["control"] = pick,keep
    return np.array(guards)


@cache
def data(i):
    return atlas(i)


def train(block,i,t,d,a,guards,beta,observation=None):
    x = d["grid"]
    step = x[1]-x[0]
    w = strength(a,t)
    wet = deposit(x,a.center.values,w)+d[f"weak{t}"]
    co = carbon_monoxide()
    co = co[co.nu.between(x[0],x[-1])]
    carbon = deposit(x,co.nu.values,strength(co,t,CO)) if len(co) else np.zeros(len(x))
    nu,y,ok = data(i) if observation is None else observation
    # The far infrared fits have much narrower kernels.
    margin = 1.8 if observation is None else .3
    sub = (nu>=block*100+margin)&(nu<block*100+100.-margin)
    nu,y,ok = nu[sub],y[sub],ok[sub]
    valid = ok&(y>.45)&(y<1.15)
    for site in guards:
        valid &= abs(C*np.log(nu*site/1.e4))>90.
    if valid.sum()<=900:
        return (dict(block=block,spectrum=i,temp=t,beta=beta,controls=valid.sum()),)
    coord = (nu-nu.mean())/50.
    poly = np.polynomial.legendre.legvander(coord,3)
    def width(mass,extra):
        return np.hypot(float(doppler_sigma(float(nu.mean()),float(t),mass)),extra*nu.mean()/C)
    sig = [width(m,0.) for m in (18.,28.)]
    def profiles(p):
        blur = p[3]*nu.mean()/C
        profiles = []
        for g,s,r in zip((wet,carbon),sig,p[:2]):
            f = gaussian_filter1d(g,np.hypot(s,blur)/step)
            profiles.append(np.interp(nu*(1.-p[2]/C),x,f)*np.exp(r)*1.e20/step)
        return profiles
    def model(p):
        h,c = profiles(p)
        return np.exp(poly@p[4:])*(1+h+c)**(-beta)
    start = np.r_[0.,-1.,-.5,1.6,np.zeros(4)]
    def loss(p):
        return np.r_[(model(p)-y)[valid]/.01,(p-start)/[3.,4.,1.,2.,.12,.07,.05,.05]]
    lo = np.r_[-8.,-10.,-3.,.1,np.full(4,-.5)]
    hi = np.r_[6.,5.,3.,6.,np.full(4,.5)]
    result = least_squares(loss,start,bounds=(lo,hi),loss="soft_l1",ftol=2.e-7)
    assert result.success
    p = result.x
    h,c = profiles(p)
    pred = model(p)
    scatter = max(.003,np.median(abs(pred[valid]-y[valid]))*1.4826)
    meta = dict(block=block,spectrum=i,temp=t,beta=beta,wet=p[0],co=p[1],shift=p[2],
                extra=p[3],controls=valid.sum(),noise=scatter,bounds=sum(result.active_mask!=0))
    spread = width(18.,p[3])
    return meta,nu*(1-p[2]/C),y,ok,pred,h,c,spread,w*np.exp(p[0])*1.e20


def contrasts(a,fit):
    meta,x,y,ok,pred,h,c,width,s = fit
    beta = meta["beta"]
    noise = meta["noise"]
    z = states()
    peak = s/(np.sqrt(2*np.pi)*width)
    # Reference distribution at lines with independently constrained positions.
    control = a.control&(a.links>=8)&(a.err<.003)&(a.el>1200)&(s>np.percentile(s,99.45))
    for row in a[(a.region>0)|control].itertuples():
        nu = row.center
        v = C*np.log(x/nu)
        use = ok&(abs(v)<10.)
        if use.sum()<14 or sum(use&(abs(v)<2.))<3 or np.ptp(v[use])<15.:
            continue
        f,g = pred[use],1.+h[use]+c[use]
        u = x[use]-nu
        def line(dx):
            return peak[row.Index]*np.exp(-.5*((u-dx)/width)**2)
        target = line(0.)
        def response(delta):
            return f*((1.+delta/g)**(-beta)-1.)
        # Project local continuum and propagate velocity, neighboring water
        # and carbon opacity as well as the fitted common width.
        apart = np.maximum(h[use]-target,0.)
        velocity = np.gradient(pred,x)[use]*nu/C
        spread = (np.gradient(np.gradient(pred,x),x)*width**2)[use]
        controls = np.column_stack([.35*velocity,.1*spread,
                       response(.20*apart),response(.20*c[use])])
        other = z["w24"][row.u]-z["w24"][row.l]
        tests = dict(increase=response(.1*target),decrease=response(-.1*target),
                     remove=response(-target),original=response(line(row.nu-nu)-target))
        if np.isfinite(other):
            tests["network"] = response(line(other-nu)-target)
        else:
            tests["network"] = np.zeros_like(f)
        basis = np.column_stack([f,f*v[use]/10.])
        r = y[use]-f
        def pad(v):
            return np.pad(v,[(0,64-len(r)),(0,0)][:v.ndim])/noise
        b = orthramp_gaussian(pad(r),pad(basis),pad(np.column_stack(list(tests.values()))),
                               np.ones(64),gaussian_modes=pad(controls))
        q,m = np.asarray(b["q"]),np.asarray(b["score"])
        gain = dict(zip(tests,2*m-q))
        if q[0]<1.e-10:
            continue
        yield dict(block=meta["block"],spectrum=meta["spectrum"],temp=meta["temp"],
                   beta=beta,region=row.region,u=row.u,l=row.l,nu=nu,el=row.el,
                   n=use.sum(),fraction=target@target/(target@(g-1.)),
                   depth=max(tests["remove"]),q=q[0],scale=1+.1*m[0]/q[0],
                   noise=noise,**gain)


def run(name,blocks):
    sites = pd.read_csv(E/"identifications.csv").query("count_once").set_index("region",drop=False)
    fits,rows,targets = [],[],[]
    for block in blocks:
        d,a = lines(block)
        guards = identify(a,sites)
        targets.append(a[a.region>0].assign(block=block))
        for i in (4,1):
            for t in TEMPS:
                for beta in (.35,1.):
                    fit = train(block,i,t,d,a,guards,beta)
                    if len(fit)==1:
                        fits.append(fit[0])
                        continue
                    rows.extend(contrasts(a,fit))
                    fits.append(fit[0])
                    print(block,i,t,beta,len(rows),fit[0]["shift"],flush=True)
    tests = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["block","spectrum","region"])
    for suffix,frame in (("fits",pd.DataFrame(fits)),("tests",tests),
                         ("targets",pd.concat(targets))):
        frame.to_csv(f"{name}_{suffix}.csv",index=False,float_format="%.9g")


if __name__=="__main__":
    run(sys.argv[1],list(map(int,sys.argv[2:])))
