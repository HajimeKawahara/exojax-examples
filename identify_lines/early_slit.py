"""Extract the broad 1 January 2023 trace and its two spatial halves."""

import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from eso_split import D,X,detector,exposure,fits,read,tilt


def aperture(frame,var,y0,slope,curve,nod):
    # Rectify the wavelength tilt before summing the wide spatial profile.
    y = np.arange(-32.,33.)[None,:]
    offset = y+(35.2 if nod=="B" else -35.2)
    x = X[:,None]+offset*(slope[:,None]+curve[:,None]*offset)
    row = y0[:,None]+offset
    data,noise = [map_coordinates(z,[row,x],order=1,cval=np.nan) for z in (frame,var)]
    # Estimate a smooth spatial profile in eight bins. The two halves have
    # different amounts of each component and do not isolate A or B.
    prof = np.nanmedian(data.reshape(8,256,-1),axis=1)
    prof = np.maximum(prof-np.nanmedian(prof[:,abs(y[0])>27],axis=1)[:,None],0.)
    basis = np.array([np.interp(X,np.arange(128,2048,256),p) for p in prof.T]).T
    basis /= np.sum(basis,axis=1)[:,None]
    mat = np.stack([basis*(y<=0),basis*(y>0),np.ones_like(data),np.broadcast_to(y/32.,data.shape)],axis=2)
    mask = np.isfinite(data+noise)&(noise>0)
    w = np.where(mask,1./noise,0.)
    values = np.where(mask,data,0.)
    for _ in range(3):
        a = mat.transpose(0,2,1)*w[:,None,:]
        cov = np.linalg.pinv(a@mat,hermitian=True,rcond=1.e-10)
        fit = (cov@a@values[:,:,None])[:,:,0]
        err = np.abs(np.sum(mat*fit[:,None,:],axis=2)-values)
        w[err>5*np.hypot(np.sqrt(noise),.06*abs(values))] = 0.
    valid = (w>0).sum(1)>=44
    for k in [None,0,1]:
        h = np.r_[.5,.5,0.,0.] if k is None else np.eye(4)[k]
        flux = fit@h
        sigma = np.sqrt(np.maximum(0.,h@cov@h))
        yield np.where(valid&(sigma>0),[flux,sigma],np.nan)


def main():
    records = [[x.text for x in r] for r in ET.parse(D/"earlyMaster.xml").findall(".//{*}TR")]
    def frame(i):
        r = records[i]
        stem = r[1].split("/")[-1].replace(":","_")
        path, = D.glob(stem+".fits*")
        assert path.stat().st_size==int(r[7])
        return read(path)
    product, = D.parent.glob("ADP*289.fits")
    p = exposure(product)
    images = [frame(i) for i in range(4)]
    h = fits.getheader(product)
    assert [a[0].header["ARCFILE"] for a in images]==[h[f"PROV{i+1}"] for i in range(4)]
    flat,dark = [[frame(k) for k in range(i,i+3)] for i in (7,10)]
    assert len({(f[0].header["ESO DET SEQ1 DIT"],f[0].header["ESO DET NDIT"])
                for f in flat+dark})==1
    tw,lin,etalon = map(frame,[5,6,18])
    rows,out = [],{}
    for det in (1,2,3):
        fp,pairs = detector(det,lin,flat,dark,etalon,images)
        for r in tw[det].data:
            m = int(r["Order"])
            if (m,det) not in p["chips"]:
                continue
            y0,st = [np.polyval(r[k][::-1],X+1) for k in ("All","SlitPolyB")]
            y0 -= 1.
            b,c,error = tilt(fp,y0,st)
            for j,(data,var) in enumerate(pairs):
                nod = images[j][0].header["ESO SEQ NODPOS"]
                for side,(f,e) in zip(["sum","lower","upper"],aperture(data,var,y0,b,c,nod)):
                    key = f"{m}{det}_{j}_{side}"
                    out[key] = np.array([f,e])
                    rows.append(dict(key=key,chip=m*10+det,frame=j,nod=nod,side=side,
                                     valid=np.isfinite(f).sum(),sn=np.nanmedian(f/e),
                                     tilt=b[1024],error=error))
            print(det,m,error,flush=True)
    assert len(rows)==12*len(p["chips"])
    pd.DataFrame(rows).to_csv("early_slit.csv",index=False,float_format="%.9g")
    np.savez_compressed("early_slit.npz",**out)


if __name__=="__main__":
    main()
