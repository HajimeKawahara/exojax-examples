"""Predict the A0V division imprint at Br gamma and delta in the original data."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from epochs import exposures
from frames import native
from rr_lsf import C,DX,atmosphere,fit,fwhm,spectra
from rrisa import ORDERS,read

E = Path("mceg/evidence")


def correction(spec,sky,center):
    w,y,_,_,_,s,err,_,cont = spec
    x = C*np.log(w)
    v = x-C*np.log(center)
    with np.errstate(invalid="ignore",divide="ignore"):
        ratio = cont/y
        var = err*(ratio/s)**2
    keep = np.isfinite(ratio+var)&(ratio>.06)&(ratio<1.3)&(var>0)
    params = fit(sky,x,ratio,np.sqrt(.008**2+var),keep&(abs(v)>330),85,2010,fwhm(w.mean()))
    if not params or not params["ok"]:
        return None
    u,z = sky
    tau = np.array([params[k] for k in ("water","ch4","co2","dry")])@z
    y = gaussian_filter1d(np.exp(-tau),params["fwhm"]/(2.35482*DX))
    dv = params["shift"]+params["slope"]*(2*(x-x[85])/(x[2009]-x[85])-1)
    tr = np.interp(x-dv,u,y)
    good = keep&(tr>.35)
    wing = good&(abs(v)>330)&(abs(v)<820)
    if wing.sum()<30:
        return None
    # The common science numerator has cancelled. Remove only a
    # smooth offset and slope in the wings of the Vega-divided standard.
    b = np.polynomial.Polynomial.fit(v[wing],np.log(ratio[wing]/tr[wing]),1)
    signal = np.where(good,tr*np.exp(b(v))/ratio-1,np.nan)
    return x-dv,tr,signal,params


def run():
    a = pd.read_csv(E/"a1_groups.csv")
    spring,data = spectra("rrSpring")
    # The first two exposures use the standard observed after the target
    # according to Table A1. This standard survives in a nearby RRISA group.
    path = Path("data/rrisa/SDCH_20180421_0037.tar.gz")
    log = pd.read_csv("data/reduced_log.csv",low_memory=False).set_index("FILENAME",drop=False)
    header,extra = read(path,log.loc[path.name.split(".")[0]+".fits"])
    assert header[1]=="HIP 41373" and int(header[2])==41
    rows,curves = [],[]
    for m,t,rest in [(82,2.16681,2.166117845),(92,1.94519,1.94509)]:
        with ZipFile("data/each_epoch_spectra.zip") as archive:
            obs,bvc,_ = exposures(archive,m)
        baselines = {c:native(obs,c,m,pd.read_csv("table4.csv").rest_um) for c in "AB"}
        cal = pd.read_csv(E/f"rrGrad{m}_fits.csv").set_index("file")
        w = data[m][:,0]
        sky = atmosphere(C*np.log(w.min())-10.,C*np.log(w.max())+10.)
        fitted = {}
        for j,r in enumerate(spring.itertuples()):
            if r.atlas_index<0 or r.file not in cal.index:
                continue
            row = log.loc[r.file.split(".")[0]+".fits"]
            ids = [f"SDCH_{r.civil}_{int(k):04d}.fits" for k in row.FILES.split() if k!="999"]
            pair = a[a.file.isin(ids)]
            assert len(pair)==2 and pair.standard.nunique()==1
            star = pair.standard.iloc[0]
            key = (r.civil,star,r.standard_id)
            if key not in fitted:
                std = data[m][j] if r.atlas_index else extra[list(ORDERS).index(m)]
                assert (star==r.standard if r.atlas_index else star==header[1])
                fitted[key] = correction(std,sky,rest)
            if fitted[key] is None:
                continue
            x,tr,g,params = fitted[key]
            for i in pair.index:
                # Transfer from the registered telluric frame of the standard
                # to the science frame. Index the target on barycentric pixels.
                u = C*np.log(obs[i,:,0])
                z = u-bvc[i]-cal.loc[r.file,"sky"]
                prediction = np.interp(z,x,g,left=np.nan,right=np.nan)
                transmission = np.interp(z,x,tr)
                for c,(rv,flux,err,resid) in baselines.items():
                    v = u-C*np.log(t)-C*np.log1p(rv/C)
                    good = (abs(v)<145)&np.isfinite(prediction+resid[i])&(err[i]<.25)
                    meta = dict(order=m,target=t,component=c,index=i,standard=star,civil=r.civil,
                                flagged=pair.flagged[i],R=params["R"],mad=params["mad"])
                    curves.append(pd.DataFrame(dict(**meta,v=v[good],obs=resid[i,good],
                        prediction=prediction[good],transmission=transmission[good])))
                    for cut in [.35,.65,.85]:
                        use = good&(abs(v)<=6)&(transmission>=cut)
                        if use.any():
                            rows.append(dict(**meta,cut=cut,n=use.sum(),obs=resid[i,use].mean(),
                                             prediction=prediction[use].mean()))
        print(m,len(fitted),len(rows),flush=True)
    pd.DataFrame(rows).to_csv("a0_cores.csv",index=False,float_format="%.10g")
    pd.concat(curves).to_csv("a0_shapes.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    run()
