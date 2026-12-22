"""Transfer the order discrepancy across dates in stellar and local frames."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from edge_contrast import C,E
from epochs import exposures

T = 1.78081
COL = np.arange(1930,2009)


def ratios(spec,i,xx):
    w,a,ea,b,eb = spec[i].T
    x = C*np.log(w/T)
    ok = (a>0.)&(b>0.)&(ea>0.)&(eb>0.)&(ea<.25)&(eb<.25)
    def sample(y):
        return np.interp(xx,x,np.log(np.where(ok,y,np.nan)),left=np.nan,right=np.nan)
    return np.array([sample(a)-sample(b),sample(ea)-sample(eb)])


def contrasts(log):
    with ZipFile("data/each_epoch_spectra.zip") as z:
        r,bvc,_ = exposures(z,100)
        b,check,_ = exposures(z,101)
    np.testing.assert_allclose(bvc,check)
    np.testing.assert_allclose(log.bvc,bvc)
    x = C*np.log(b[:,COL,0]/T)
    a = np.array([ratios(b,i,q)-ratios(r,i,q) for i,q in enumerate(x)])
    a = np.concatenate([a,a[:,0:1]-a[:,1:2]],axis=1)
    return x,a


def score(x,a,log):
    train = log.rrisa.to_numpy()
    dates = log.civil.to_numpy()
    reference = np.median(x[train],axis=0)
    origin = np.median(log.bvc[train])
    for frame,u in dict(column=np.broadcast_to(reference,x.shape),
                        observer=x-log.bvc.to_numpy()[:,None]+origin,stellar=x).items():
        for j,kind in enumerate(["flux","error","snr"]):
            def template():
                # Equal weight for dates. Center predictions only on their blue flank.
                y = np.array([np.interp(reference,v,f,left=np.nan,right=np.nan)
                              for v,f in zip(u[train],a[train,j])])
                y = np.array([np.nanmedian(y[dates[train]==d],axis=0) for d in np.unique(dates[train])])
                return np.nanmedian(y,axis=0)
            t = template()
            for i in np.flatnonzero(~train):
                pred = np.interp(u[i],reference,t,left=np.nan,right=np.nan)
                f = a[i,j]
                side = (COL>=1946)&(COL<1967)
                for start,end in [(1973,1999),(1976,1993),(1978,1989)]:
                    test = (COL>=start)&(COL<end)
                    if not np.isfinite((f+pred)[test|side]).all():
                        continue
                    d = f-pred
                    resid = d-np.median(d[side])
                    yield dict(frame=frame,signal=kind,day=dates[i],epoch=i,bvc=log.bvc[i],
                               start=start,end=end,rms=np.sqrt(np.mean(resid[test]**2)),
                               raw=np.sqrt(np.mean((f[test]-np.median(f[side]))**2)),
                               mae=np.mean(abs(resid[test])),offset=np.median(d[side]))


if __name__=="__main__":
    log = pd.read_csv(E+"standard_links.csv")
    assert np.array_equal(log["index"],np.arange(len(log)))
    assert log.civil[log.rrisa].max()<log.civil[~log.rrisa].min()
    x,a = contrasts(log)
    s = pd.DataFrame(score(x,a,log))
    # A date or exposure cannot enter the comparison in only one frame.
    keys = ["epoch","signal","start"]
    s = s[s.groupby(keys).frame.transform("size")==3]
    s.to_csv("edge_motion.csv",index=False,float_format="%.9g")
    pd.DataFrame([dict(day=d,column=p,v=np.median(x[log.civil==d,k]),
                       linked=log.rrisa[log.civil==d].iloc[0],
                       **dict(zip(["flux","error","snr"],np.nanmedian(a[log.civil==d,:,k],axis=0))))
                  for d in log.civil.unique() for k,p in enumerate(COL)]).to_csv(
        "edge_columns.csv",index=False,float_format="%.9g")
