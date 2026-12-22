"""Predict the edge response in order 101 from independent order overlaps."""

from zipfile import ZipFile
import warnings

import numpy as np
import pandas as pd

from epochs import C,exposures

PIX = np.arange(1870,2011)
T = 1.78081
E = "mceg/evidence/"


def med(y,axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore","All-NaN slice encountered")
        return np.nanmedian(y,axis=axis)


def overlap(blue,red,col,sn):
    def log_flux(s):
        f,e = s[:,:,col],s[:,:,col+1]
        ok = np.isfinite(f)&(e>0.)&(e<.25)&(f>sn*e)
        return np.log(np.where(ok,f,np.nan))
    w = blue[:,PIX,0]
    other = np.array([np.interp(u,v,y,left=np.nan,right=np.nan)
                      for u,v,y in zip(w,red[:,:,0],log_flux(red))])
    ratio = log_flux(blue)[:,PIX]-other
    ref = ratio[:,(PIX>=1946)&(PIX<=1966)]
    return ratio-np.where(np.isfinite(ref).sum(1)>=10,med(ref,1),np.nan)[:,None]


def read():
    centers = pd.read_csv("table4.csv").rest_um.values
    with ZipFile("data/each_epoch_spectra.zip") as z:
        red,_,_ = exposures(z,99)
        for m in range(100,122):
            blue,bvc,_ = exposures(z,m)
            w = blue[:,PIX,0]
            use = np.ones(w.shape,bool)
            for t in centers:
                if w.min()*.999<t<w.max()*1.001:
                    use &= abs(C*np.log(w/t)-18.)>110.
            for c,col in zip("AB",[1,3]):
                for sn in (5,10):
                    y = overlap(blue,red,col,sn)
                    yield (m,c,sn),(w,use,y,bvc)
            red = blue


def compare(data,log,profile):
    for c in "AB":
        for sn in (5,10):
            w,_,y,bvc = data[101,c,sn]
            np.testing.assert_allclose(log.bvc,bvc)
            v = C*np.log(w/T)-18.
            controls = []
            for m in range(100,122):
                _,use,f,_ = data[m,c,sn]
                keep = abs(m-101)>1
                # Keep the entire normalization interval outside the guard.
                usable = use&use[:,(PIX>=1946)&(PIX<=1966)].all(1,keepdims=True)
                if keep:
                    controls.append(np.where(usable,f,np.nan))
                day = np.array([med(f[log.civil==d]) for d in log.civil.unique()])
                profile.append(pd.DataFrame(dict(component=c,sn=sn,order=m,pixel=PIX,
                    dates=np.isfinite(day).sum(0),value=med(day),training=keep,
                    allowed=usable.sum(0))))
            controls = np.array(controls)
            number = np.isfinite(controls).sum(0)
            pred = np.where(number>=5,med(controls),np.nan)
            for i,r in enumerate(log.itertuples()):
                keep = np.isfinite(pred[i]+y[i])
                for half in (6.,15.):
                    valid = keep&(abs(v[i])<=half)
                    if valid.sum()<2:
                        continue
                    a,b = y[i,valid],pred[i,valid]
                    yield dict(day=r.civil,epoch=i,linked=r.rrisa,snr=sn,component=c,
                               span=half,pixels=len(a),min_orders=number[i,valid].min(),
                               measured=a.mean(),prediction=b.mean(),remaining=(a-b).mean(),
                               before=np.sqrt(np.mean(a*a)),after=np.sqrt(np.mean((a-b)**2)))


if __name__=="__main__":
    log = pd.read_csv(E+"standard_links.csv")
    profile = []
    d = pd.DataFrame(compare(dict(read()),log,profile))
    d.to_csv("edge_repeat.csv",index=False,float_format="%.9g")
    pd.concat(profile).to_csv("edge_repeat_orders.csv",index=False,float_format="%.9g")
