"""Extract the two 2018 RRISA traces with an independent sky in each column."""

from io import BytesIO
import tarfile

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from eso_split import X,extract,moffat
from rr_register import C,spectra

Y = np.arange(100.)
SITES = {100:1.78081,101:1.78081,118:1.51877,119:1.51877}


def shape(d,w,guard):
    mask = (X>80)&(X<1970)
    for t in guard:
        mask &= abs(C*np.log(w/t)-18.)>130.
    f = np.nan_to_num(np.nanmedian(d[:,mask],axis=1))
    f /= max(f.max(),1.e-6)
    a = np.argmax((f[:-18]+f[18:])[14:67])+14
    def fit(profile,start):
        def loss(p):
            i,sep,width,beta,b,h,c,slope = p
            return (b*moffat(Y-i,width,beta)+h*moffat(Y-i-sep,width,beta)
                    +c+slope*(Y-50.)/50.-profile)
        z = least_squares(loss,start,bounds=([10,15,5,1,.1,.1,-.25,-.15],
                           [68,21,34,8,1.5,1.5,.25,.15]),loss="soft_l1",f_scale=.025)
        return z.x,np.median(abs(z.fun))
    p,err = fit(f,[a,18,13,2.5,.82,.92,0.,0.])
    rows = []
    for q in np.array_split(X,5):
        ix = q[mask[q]]
        if len(ix)<60:
            continue
        v = np.nan_to_num(np.nanmedian(d[:,ix],axis=1))
        if v.max()<=0.:
            continue
        v /= v.max()
        r,e = fit(v,p)
        if e<.04 and abs(r[0]-p[0])<3 and abs(r[2]-p[2])<5:
            rows.append([ix.mean(),*r[:4]])
    if len(rows)<2:
        rows = [[1024.,*p[:4]]]
    x,*params = np.array(rows).T
    loc,sep,width,beta = [np.interp(X,x,v) for v in params]
    return [loc,loc+sep],width,beta,dict(lower=p[0],separation=p[1],width=p[2],beta=p[3],
                                           error=err,bins=len(rows),drift=np.ptp(loc))


def reduce(row,data,orders,guard):
    frames,quality,sky = {},[],[]
    with tarfile.open("data/rrisa/"+row.file) as archive:
        for f in archive:
            if not f.name.endswith((".spec2d.fits",".var2d.fits")):
                continue
            assert f.isfile() and f.size<50_000_000
            arr = fits.getdata(BytesIO(archive.extractfile(f).read()))
            band = f.name[3]
            if f.name.endswith(".spec2d.fits"):
                frames[band] = arr
                continue
            lo = {"H":98,"K":71}[band]
            for m in orders:
                if not lo<=m<lo+len(arr):
                    continue
                d,var = frames[band][m-lo],arr[m-lo]
                w = data[m][row.Index,0]
                assert d.shape==var.shape==(100,len(X))
                centers,width,beta,info = shape(d,w,guard)
                info.update(file=row.file,civil=row.civil,order=m)
                valid = np.isfinite(var)&(var>0.)
                psfs = extract(d.T,np.where(valid,var,np.nan).T,np.broadcast_to(Y-50.,d.T.shape),
                               [q-50. for q in centers],width,beta)
                parts = []
                for j,(signal,err,narrow,leak) in enumerate(psfs):
                    info["leak"+str(j)] = np.nanmedian(leak)
                    info["sn"+str(j)] = np.nanmedian(signal/err)
                    parts.append([signal,err,narrow])
                quality.append(info)
                if m in SITES:
                    # Sky rows outside both PSFs supply a separate diagnostic.
                    outer = (Y[:,None]<centers[0]-22)|(Y[:,None]>centers[1]+22)
                    valid = (outer&np.isfinite(d)).sum(0)
                    background = np.nanmedian(np.where(outer,d,np.nan),axis=0)
                    near = abs(C*np.log(w/SITES[m]))<140.
                    sky.append(pd.DataFrame(dict(file=row.file,civil=row.civil,order=m,
                        target=SITES[m],wave=w[near],pixel=X[near],support=valid[near],
                        sky=background[near],merged=data[m][row.Index,3,near],
                        lower=parts[0][0][near],upper=parts[1][0][near])))
                yield m,np.asarray(parts)
    print(row.file,len(quality),flush=True)
    yield None,(quality,sky)


def slit(tag,orders):
    # Link the original wavelength and A0 arrays at run time. Only the
    # three derived extraction channels are stored in the new archive.
    log,data = spectra("rrSpring")
    meta = log.loc[log.index.repeat(2)].reset_index(drop=True)
    meta["file"] += np.tile([".low",".high"],len(log))
    result = {}
    with np.load("data/rrSlit.npz") as store:
        for m in orders:
            science,error,ap = store[str(m)].reshape(len(meta),3,len(X)).transpose(1,0,2)
            a = np.repeat(data[m],2,axis=0)
            _,_,_,orig,_,star,estar,vega,cont = a.transpose(1,0,2)
            flux = science if tag=="rrSlit" else ap
            with np.errstate(divide="ignore",invalid="ignore"):
                corrected = flux*vega/star
                a[:,8] = cont*(flux/orig)
                a[:,1] = corrected
                a[:,2] = (error*vega/star)**2+estar*(corrected/star)**2
                a[:,3] = flux
                a[:,4] = error**2
            result[m] = a
    return meta,result


if __name__=="__main__":
    log,data = spectra("rrSpring")
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    output = {str(m):[] for m in data}
    quality,sky = [],[]
    for row in log.itertuples():
        for m,item in reduce(row,data,list(data),guard):
            if m is None:
                quality.extend(item[0])
                sky.extend(item[1])
            else:
                output[str(m)].append(item)
    assert all(len(z)==len(log) for z in output.values())
    pd.DataFrame(quality).to_csv("rrSlit_trace.csv",index=False,float_format="%.9g")
    pd.concat(sky).to_csv("rrSlit_sky.csv",index=False,float_format="%.12g")
    np.savez_compressed("rrSlit.npz",**output)
