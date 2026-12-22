"""Predict the extraction signature in the later individual 2018 spectra."""

import warnings

import numpy as np
import pandas as pd

from slit_results import E,MASKS,match


def templates(log,wave,visits,t,p,v):
    rows = []
    for file,g in visits.groupby("file"):
        i = log.index.get_loc(file.rsplit(".",1)[0])
        x = 299792.458*np.log(wave[i]/t)+log.bvc.iloc[i]
        col = np.interp(g.x,x,np.arange(len(x)))
        np.testing.assert_allclose(col,np.rint(col),rtol=0.,atol=.001)
        wings = g.delta[g.v.abs().between(30.,50.)]
        if len(wings)<5:
            continue
        delta = g.delta.to_numpy()-wings.median()
        def at(a,b,limit):
            # Use only adjacent extraction samples for interpolation.
            idx = np.searchsorted(a,b).clip(1,len(a)-1)
            ok = (a[idx]-a[idx-1]<=limit)|(abs(a[idx]-b)<1.e-5)|(abs(a[idx-1]-b)<1.e-5)
            return np.where(ok,np.interp(b,a,delta,left=np.nan,right=np.nan),np.nan)
        rows.append((g.civil.iloc[0],at(np.rint(col),p,1.1),at(g.v.to_numpy(),v,2.8)))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore","All-NaN slice encountered")
        for k in (1,2):
            curves = np.array([np.nanmedian([r[k] for r in rows if r[0]==date],axis=0)
                               for date in sorted({r[0] for r in rows})])
            yield np.where(np.isfinite(curves).sum(0)>=6,np.nanmedian(curves,axis=0),np.nan)


def check():
    z = np.load("data/rrSpring.npz")
    wave = dict(zip(z["orders"],z["spectra"][:,:,0].swapaxes(0,1)))
    log = pd.read_csv(E/"rrSpring_archive.csv").set_index("file")
    a = np.load("data/native.npz")
    late = a["day"]>log.jd.max()
    assert late.sum()==51 and len(np.unique(a["day"][late]))==17
    for m,t in [(83,2.14736),(110,1.62739)]:
        for kind in MASKS:
            _,d = match(m,kind)
            for c in "AB":
                v,p,y = [a[f"{c}{m}_{t}_{k}"][late] for k in ("v","pixel","residual")]
                train = d[(d.component==c)&(d.target==t)]
                col,star = templates(log,wave[m],train,t,p,v)
                for limit in (6.,20.):
                    for i,day in enumerate(a["day"][late]):
                        use = (abs(v[i])<=limit)&np.isfinite(y[i]+col[i]+star[i])
                        if use.sum()<2:
                            continue
                        r = dict(order=m,target=t,component=c,mask=kind,day=day,
                                 bvc=a["bvc"][late][i],span=limit,n=use.sum())
                        for key,e in [("original",y),("column",y+col),("stellar",y+star)]:
                            f = e[i,use]
                            r[key] = f.mean()
                            r[key+"_rms"] = np.mean(f*f)**.5
                            r[key+"_mae"] = np.mean(abs(f))
                        yield r


if __name__=="__main__":
    tab = pd.DataFrame(check())
    assert np.isfinite(tab.column_rms).all()
    tab.to_csv("slit_transfer.csv",index=False,float_format="%.9g")
