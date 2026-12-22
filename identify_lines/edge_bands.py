"""Compare the seven open sites that lie in overlapping original orders."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from edge_repeat import C,E,exposures,med

SITES = {77:[2.32392,2.32248],78:[2.29338,2.29393],82:[2.18466],
         101:[1.78081],119:[1.51877]}
P = np.arange(1750,2048)


def pairs(z,orders,sites):
    data = {}
    red,_,_ = exposures(z,orders[0])
    for m in orders[1:]:
        blue,bvc,_ = exposures(z,m)
        w = blue[:,P,0]
        keep = np.ones(w.shape,bool)
        for t in sites:
            if .999*w.min()<t<1.001*w.max():
                keep &= abs(C*np.log(w/t)-18.)>110.
        for c,j in zip("AB",[1,3]):
            def valid(s):
                f,e = s[:,:,j],s[:,:,j+1]
                ok = np.isfinite(f)&(e>0.)&(e<.25)&(f>5.*e)
                return np.log(np.where(ok,f,np.nan))
            y = valid(blue)[:,P]-np.array([np.interp(u,v,g,left=np.nan,right=np.nan)
                      for u,v,g in zip(w,red[:,:,0],valid(red))])
            data[m,c] = (w,keep,y)
        red = blue
    return data,bvc


def checks(data,log,m,c,t):
    w,_,f = data[m,c]
    library = np.array([np.where(ok,y,np.nan) for (k,b),(_,ok,y) in data.items()
                        if b==c and abs(k-m)>1])
    for r in log.itertuples():
        i = r.Index
        v = C*np.log(w[i]/t)-18.
        at = abs(v)<=6.
        blue,red = (v>=-75.)&(v<=-32.),(v<=75.)&(v>=32.)
        y = f[i]
        z = library[:,i]
        for flanks,side in [("blue",blue),("red",red),("both",blue|red)]:
            x = np.isfinite(y)
            if flanks=="both" and min(sum(blue&x),sum(red&x))<4:
                continue
            if sum(side&x)<7 or sum(at&x)<2:
                continue
            # Every control order supplies its own normalization on the side.
            use = np.isfinite(z)&x[None,:]
            ok = ((use&side).sum(1)>=7)&((use&at).sum(1)>=2)
            if flanks=="both":
                ok &= ((use&blue).sum(1)>=4)&((use&red).sum(1)>=4)
            if ok.sum()<5:
                continue
            def contrast(d,mask):
                a = d[at&mask]
                if flanks!="both":
                    return a.mean()-d[side&mask].mean()
                coef = np.polyfit(v[side&mask],d[side&mask],1)
                return (a-np.polyval(coef,v[at&mask])).mean()
            obs = contrast(y,x)
            test = np.array([contrast(g,h) for g,h in zip(z[ok],use[ok])])
            pred = med(test)
            yield dict(order=m,component=c,target=t,epoch=i,day=r.civil,bvc=r.bvc,
                       flank=flanks,pixel=P[at&x].mean(),n=(at&x).sum(),controls=len(test),
                       measured=obs,prediction=pred,scatter=med(abs(test-pred)),
                       residual=obs-pred)


if __name__=="__main__":
    log = pd.read_csv(E+"standard_links.csv")
    centers = pd.read_csv("table4.csv").rest_um.to_numpy()
    rows = []
    with ZipFile("data/each_epoch_spectra.zip") as z:
        for orders in [range(72,95),range(99,122)]:
            data,bvc = pairs(z,orders,centers)
            np.testing.assert_allclose(log.bvc,bvc)
            for m in SITES:
                if m not in orders:
                    continue
                for t in SITES[m]:
                    for c in "AB":
                        rows.extend(checks(data,log,m,c,t))
                print(m,len(rows),flush=True)
    pd.DataFrame(rows).to_csv("edge_bands.csv",index=False,float_format="%.10g")
