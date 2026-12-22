"""Test a common A0V residual and the edge of the Br gamma replacement."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from check_atlas import C,read_order
from epochs import exposures

T = 2.16681
LO,HI = 2.16544,2.16707


def sample(x,y,w):
    return np.interp(w,x,y,left=np.nan,right=np.nan)


def reconstruct(c,raw,ids):
    """Predict the red end from nonnegative weights estimated on the blue side."""
    w,y,e,ref,ok,_,rv = read_order(c,82)
    v = C*np.log(w/T)-rv
    col = 1 if c=="A" else 3
    keep = ok&(w>=LO)&(w<=HI)
    x = raw[ids,:,0]
    z = raw[ids,:,col:col+2]
    valid = np.isfinite(z.sum(2))&(z[:,:,1]>0)&(z[:,:,1]<.25)
    rows,curves = [],[]
    for method in ["mean","variance","fitted"]:
        for guard in [20.,35.,50.]:
            train = keep&(v < -guard)
            candidates = []
            for shift in np.arange(-2.,2.01,.25):
                def matrix(a):
                    return np.array([sample(u,np.where(g,b,np.nan),w*np.exp(shift/C))
                                     for u,b,g in zip(x,a,valid)]).T
                f,s = matrix(z[:,:,0]),matrix(z[:,:,1])
                assert np.isfinite(f[keep]+s[keep]).all() and train.sum()>55
                if method=="fitted":
                    design = f
                else:
                    weight = np.ones_like(s) if method=="mean" else 1./s**2
                    design = ((f*weight).sum(1)/weight.sum(1))[:,None]
                a,_ = nnls(design[train]/e[train,None],y[train]/e[train])
                p = design@a
                score = np.sqrt(np.mean((p[train]-y[train])**2))
                candidates.append((score,shift,p,a))
            rms,dv,p,a = min(candidates,key=lambda q:q[0])
            center = keep&(abs(v)<=6)
            region = keep&(v>=-guard)
            meta = dict(component=c,method=method,guard=guard,dv=dv,rms=rms,n=train.sum())
            rows.append(dict(**meta,published=(y-ref)[center].mean(),
                       predicted=(p-ref)[center].mean(),error=(p-y)[center].mean(),
                       holdout=np.sqrt(np.mean((p[region]-y[region])**2)),
                       weights=" ".join("%.5f"%k for k in a/a.sum())))
            if guard==35.:
                ix = ok&(v>=-230)&(v<60)
                curves.append(pd.DataFrame(dict(**meta,v=v[ix],y=y[ix],model=ref[ix],
                    prediction=p[ix],inside=keep[ix])))
    return rows,curves


def contrast(raw,a):
    # Simultaneous extractions share the same multiplicative standard.
    # Use A's barycentric pixels for the ratio, keeping B on its actual velocity.
    w,ya,_,fa,oka,_,rv = read_order("A",82)
    u,yb,_,fb,okb,_,_ = read_order("B",82)
    data = [(*z.T,) for z in raw]
    data.append((w,ya,oka.astype(float),sample(u,yb,w),sample(u,okb.astype(float),w)))
    rows = []
    for i,(x,y,e,b,s) in enumerate(data):
        v = C*np.log(x/T)-rv
        m = sample(w,fa,x)/sample(u,fb,x)
        ok = np.isfinite(y+b+m)&(y>0)&(b>0)&(m>0)
        if i==len(raw):
            ok &= (e==1)&(s==1)
            name = "coadd"
        else:
            ok &= (e>0)&(s>0)&(e<.25)&(s<.25)
            name = a.standard[i]
        d = np.log(np.where(ok,y,1.)/np.where(ok,b,1.)/np.where(ok,m,1.))
        fit = ok&(abs(v)<1150)&((v < -260)|(v > 110))
        core = ok&(abs(v)<=6)
        if fit.sum()<100 or not core.any():
            continue
        for order in [0,1,2]:
            t = np.polynomial.Polynomial.fit(v[fit],d[fit],order)
            r = d-t(v)
            rows.append(dict(index=i,standard=name,degree=order,n=core.sum(),
                             center=r[core].mean(),rms=r[fit].std()))
    return rows


if __name__=="__main__":
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        raw,_,_ = exposures(archive,82)
    a = pd.read_csv("mceg/evidence/a1_groups.csv")
    ids = a.index[~a.flagged].values
    assert len(ids)==8
    results = [reconstruct(c,raw,ids) for c in "AB"]
    for label,frame in [("weights",pd.DataFrame(results[0][0]+results[1][0])),
                        ("profiles",pd.concat(results[0][1]+results[1][1])),
                        ("contrast",pd.DataFrame(contrast(raw,a)))]:
        frame.to_csv("br_"+label+".csv",index=False,float_format="%.11g")
        print(label,len(frame),flush=True)
