"""Test whether the IGRINS excess near Br gamma repeats in CRIRES+ science data."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d,minimum_filter1d
from scipy.optimize import least_squares

from ammonia_transfer import setup
from eso import C,exposure,fwhm,smooth
from telluric import V,VMR,parameters,tau

SITE,CHIP = 2.16681,(5,2)
X = np.arange(-1100.,880.,1.)
WIDTH = fwhm(SITE)


def opacity():
    # Use small overlapping chunks of the same atmosphere as the Gemini checks.
    data = np.load("data/hitran/standard_atmosphere.npz")
    x = np.arange(X[0]-30,X[-1]+30,.5)
    z = np.zeros((3,len(x)))
    for name in VMR:
        p = parameters(name,data)
        row = 0 if name=="H2O" else 1 if name=="CH4" else 2
        for start in range(0,len(x),480):
            q = slice(start,start+480)
            u = x[start]+120
            z[row,q] += np.interp(x[q]-u,V,tau(SITE*np.exp(u/C),p))
    def predict(p):
        f = np.exp(-np.exp(p[:3])@z)
        t = gaussian_filter1d(f,WIDTH/(2.35482*.5))
        return np.interp(X-p[3],x,t)
    return predict


def standard(s,model):
    # HD 93563 shows a double peak. Train the atmosphere in the wings and
    # allow a smooth intrinsic stellar profile across the entire chip.
    v = X+C*np.log(SITE/2.166117845)
    q = np.isfinite(s)&(abs(v)>350.)
    def loss(p):
        y = s/model(p[:4])-np.exp(p[4]+p[5]*v/1000+p[6]*(v/1000)**2)
        return np.r_[y[q]/.005,p[:4]/[1.5,.25,.2,.8]]
    a = least_squares(loss,np.zeros(7),loss="soft_l1",bounds=(-2.,2.))
    assert a.success
    t = model(a.x[:4])
    w = gaussian_filter1d(np.isfinite(s).astype(float),14.)
    intrinsic = gaussian_filter1d(np.nan_to_num(s/t),14.)/w.clip(.01)
    return s/intrinsic.clip(.1),intrinsic,t


def test(sci,stars,sky,s,mode,tag):
    y = smooth(sci,CHIP,X+C*np.log(SITE),WIDTH)
    base = X+sci["bvc"]
    z = X/1000.
    grid = [C*np.log(o.wave/SITE/(1+o.rv/C)) for o in stars]
    train = np.isfinite(y)&(abs(base-19)>105)
    if s is not None:
        # Interpolation must remain defined for every allowed sky shift.
        train &= minimum_filter1d(np.isfinite(s).astype(int),7,mode="constant")>0
    for v,o in zip(grid,stars):
        support = np.isfinite(np.interp(base-o.rv,v,getattr(o,mode),left=np.nan,right=np.nan))
        train &= minimum_filter1d(support.astype(int),17,mode="constant")>0
    def evaluate(p):
        a,b,c,mix,dv,diff,contrast = p[:7]
        u = base-stars[0].rv-dv+diff/2
        w = base-stars[1].rv-dv-diff/2
        def blend(name):
            return sum(m*np.interp(x,v,getattr(o,name))
                       for m,x,v,o in zip([mix,1-mix],[u,w],grid,stars))
        t = sky(p[7:]) if s is None else np.interp(X-p[8],X,s)**np.exp(p[7])
        f = y/(np.exp(a+b*z+c*z**2)*t)
        return mix*u+(1-mix)*w,1+(f-1)/contrast,blend(mode),blend("y"),t
    def loss(p):
        v,f,g,_,_ = evaluate(p)
        prior = [1.5,.25,.2,.8] if s is None else [.35,.8]
        return np.r_[p[6]*(f-g)[train]/.008,p[1:3]/.08,p[4:6]/[3.,1.5],(p[6]-1)/.3,p[7:]/prior]
    lo = np.r_[[-2.,-.5,-.5,0.,-5.,-3.,.25],[-3.,-.8,-.8,-2.] if s is None else [-.8,-2.]]
    hi = -lo
    hi[3],hi[6] = 1.,1.75
    init = np.zeros(len(lo))
    init[3],init[6] = .5,1.
    fit = least_squares(loss,init,loss="soft_l1",bounds=(lo,hi))
    assert fit.success
    v,f,g,ig,t = evaluate(fit.x)
    r,d = f-g,ig-g
    mask = (abs(v)<=50)&np.isfinite(r+d)
    key = dict(night=sci["night"],science=sci["id"],reference=mode,standard=tag)
    fitrow = dict(**key,controls=train.sum(),rms=np.std(r[train]),mix=fit.x[3],dv=fit.x[4],
                  split=fit.x[5],contrast=fit.x[6],**{f"p{j}":val for j,val in enumerate(fit.x[7:])})
    rows = []
    for cut in (.85,.95,.98):
        use = mask&(t>=cut)
        core = use&(abs(v)<=6)
        row = dict(**key,cut=cut,pixels=use.sum(),center=core.sum())
        if core.any():
            row.update(eso=r[core].mean(),igrins=d[core].mean())
        if use.sum()>=20:
            x = np.column_stack([np.ones(use.sum()),v[use]])
            u = np.column_stack([r[use],d[use]])
            a,b = (u-x@np.linalg.lstsq(x,u,rcond=None)[0]).T
            row.update(corr=np.corrcoef(a,b)[0,1],scale=a@b/(b@b),gain=np.std(a)-np.std(a-b))
        rows.append(row)
    use = abs(v)<175
    frame = pd.DataFrame(dict(**key,v=v[use],sky=t[use],data=f[use],model=g[use],igrins=ig[use]))
    return fitrow,rows,frame


if __name__=="__main__":
    sky = opacity()
    stars = [setup(c,82)[0] for c in "AB"]
    data = [exposure(p) for p in sorted(Path("data").glob("ADP*.fits"))]
    fits,rows,samples,profiles = [],[],[],[]
    for sci in data:
        if not sci["science"]:
            continue
        choices = {"none":None}
        for std in data:
            if std["science"] or std["night"]!=sci["night"]:
                continue
            s = smooth(std,CHIP,X+C*np.log(SITE),WIDTH)
            tr,f,t = standard(s,sky)
            choices[std["id"]] = tr
            profiles.append(pd.DataFrame(dict(standard=std["id"],v=X,flux=s,intrinsic=f,sky=t)))
        for tag,s in choices.items():
            for mode in ("ref","direct"):
                fit,d,z = test(sci,stars,sky,s,mode,tag)
                fits.append(fit)
                rows.extend(d)
                samples.append(z)
    for label,d in zip(["fits","tests","profiles","standards"],
                       [pd.DataFrame(fits),pd.DataFrame(rows),pd.concat(samples),pd.concat(profiles)]):
        d.to_csv("br_gamma_"+label+".csv",index=False,float_format="%.10g")
