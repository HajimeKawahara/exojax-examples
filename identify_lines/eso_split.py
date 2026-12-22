"""Extract both components of the 2023 Jan 2 CRIRES+ sequence separately."""

from pathlib import Path
from io import BytesIO
import subprocess

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import least_squares, minimize_scalar

from eso import C,exposure

D = Path("data/eso_raw")
X = np.arange(2048)
Z = (X-1024)/1024.


def read(path):
    src = (BytesIO(subprocess.check_output(["uncompress","-c",path]))
           if path.suffix==".Z" else path)
    f = fits.open(src)
    assert all(h.verify_checksum()==h.verify_datasum()==1 for h in f),path
    return f


def poly(z,v,n,scale):
    init = np.polynomial.polynomial.polyfit(z,v,n)
    def f(p):
        return np.polynomial.polynomial.polyval(z,p)-v
    p = least_squares(f,init,loss="soft_l1",f_scale=scale).x
    return np.polynomial.polynomial.polyval(Z,p),np.median(abs(f(p)))


def column(frame,center,left,right):
    dy = np.arange(left,right)
    row = np.rint(center).astype(int)[:,None]+dy
    assert (row>=0).all()
    return np.where(row<len(frame),frame[row.clip(max=len(frame)-1),X[:,None]],np.nan),row-center[:,None]


def tilt(fp,y0,static):
    # Track FPET fringes at six slit heights relative to the center.
    measured = []
    def strip(offset):
        f,_ = column(fp,y0,offset-3,offset+4)
        s = np.nanmedian(f,axis=1)
        s = np.interp(X,X[np.isfinite(s)],s[np.isfinite(s)])
        s -= gaussian_filter1d(s,12.)
        return s
    ref = strip(0)
    for offset in (-60,-40,-20,20,40,60):
        image = strip(offset)
        for i in range(64,2048,128):
            x = X[i-54:i+54]
            def loss(d):
                a,b = ref[x],np.interp(x+d,X,image)
                return 1.-(a@b)/np.sqrt((a@a)*(b@b))
            d = static[i]*offset
            result = minimize_scalar(loss,bounds=(d-3.,d+3.),method="bounded")
            if result.fun<.1:
                measured.append((Z[i],offset,result.x))
    z,dy,dx = np.array(measured).T
    assert len(z)>=45,len(z)
    # Allow curvature along the slit and a weak tilt change across the chip.
    def disp(p,x,y):
        return (p[0]+p[1]*x+p[2]*x*x)*y+(p[3]+p[4]*x)*y*y
    fit = least_squares(lambda p: disp(p,z,dy)-dx,np.zeros(5),
                        loss="soft_l1",f_scale=.04)
    return (disp(fit.x,Z,1)-disp(fit.x,Z,-1))/2,(fit.x[3]+fit.x[4]*Z),np.median(abs(fit.fun))


def moffat(dx,width,beta):
    return (1.+4.*np.expm1(np.log(2.)/beta)*(dx/width)**2)**(-beta)


def profile(d,y,double):
    # A constant FWHM and beta are shared by the two PSFs within each bin.
    # Use the actual row coordinate when the trace crosses a pixel boundary.
    params = []
    for q in np.array_split(X,16):
        yb = np.median(y[q],axis=0)
        f = np.nanmedian(d[q],axis=0)
        f /= np.nanmax(f)
        mask = np.isfinite(f)
        if mask.sum()<len(f)*.8:
            continue
        def objective(p):
            center,w,beta,h,c,sl = p[:6]
            psf = h*moffat(yb-center,w,beta)+c+sl*yb/20.
            if double:
                psf += p[6]*moffat(yb-center-p[7],w,beta)
            return (psf-f)[mask]
        p0 = [0.,6.,2.,.95,.01,0.]
        lo,hi = [-8.,2.,1.,.25,-.2,-.1],[8.,12.,8.,1.5,.2,.1]
        if double:
            p0 += [.72,14.]
            lo += [.15,12.]
            hi += [1.6,16.]
        fit = least_squares(objective,p0,bounds=(lo,hi),f_scale=.018,loss="soft_l1")
        if np.median(abs(fit.fun))<.05:
            p = fit.x
            params.append([Z[q].mean(),*p[:3],p[7] if double else 0.])
    assert len(params)>=8,len(params)
    z,*v = np.array(params).T
    (center,dc),(width,dw),(beta,_),(sep,ds) = [poly(z,a,k,s)
            for a,k,s in zip(v,(2,2,1,1),(.06,.15,.20,.08))]
    return center,width,beta.clip(1.,8.),sep,dict(bins=len(z),dy=dc,dw=dw,ds=ds)


def extract(d,var,y,centers,width,beta):
    # Fit the PSFs and local sky together. Preserve a narrow aperture as a
    # check under a different sensitivity to the other star and PSF wings.
    cols = [moffat(y-u[:,None],width[:,None],beta[:,None]) for u in centers]
    mat = np.stack(cols+[np.ones_like(y),y/20.],axis=2)
    valid = np.isfinite(d+var)
    w = np.where(valid,1./var,0.)
    f = np.nan_to_num(d,nan=0.,posinf=0.,neginf=0.)
    for j in range(3):
        b = mat.transpose(0,2,1)*w[:,None,:]
        cov = np.linalg.pinv(b@mat,hermitian=True,rcond=1.e-9)
        sol = (cov@b@f[...,None])[...,0]
        pred = np.sum(mat*sol[:,None,:],axis=2)
        if j<2:
            w[abs(pred-f)>5*np.hypot(np.sqrt(var),.04*abs(pred))] = 0.
    for k,(u,psf) in enumerate(zip(centers,cols)):
        use = abs(y-u[:,None])<=2.5
        mask = (w>0)&use
        good = (mask.sum(1)>=3)&((w>0).sum(1)>len(cols)*8)&(cov[:,k,k]>0.)
        scale = np.sum(moffat(np.arange(-2,3),width[:,None],beta[:,None]),axis=1)
        flux = scale*sol[:,k]
        err = scale*np.sqrt(cov[:,k,k].clip(0.))
        sky = sol[:,None,-2]+sol[:,None,-1]*y/20.
        aperture = ((f-sky)*mask).sum(1)*scale/(mask*psf).sum(1).clip(.01)
        # Predicted cross-talk of a raw 5-pixel aperture for equal peaks.
        leak = (mask*(mat[:,:,1-k] if len(cols)==2 else 0.)).sum(1)/(mask*psf).sum(1).clip(.01)
        yield [np.where(good,v,np.nan) for v in (flux,err,aperture,leak)]


def detector(det,lin,flat,dark,etalon,images):
    a,b,c = lin[f"CHIP{det}.INT1"].data.astype(np.float32)
    def correct(frame):
        x = frame[det].data.astype(np.float32)
        fac = np.where(x>4000.,a+x*(b+c*x),1.)
        return np.where((x<30000.)&(fac>.95)&(fac<1.2),x*fac,np.nan)
    back = np.median([correct(f) for f in dark],axis=0)
    lamp = np.median([correct(f) for f in flat],axis=0)-back
    ok = (lamp>1000.)&(lamp<27000.)&(abs(back)<200.)
    slow = gaussian_filter(np.where(ok,lamp,0.),(3.,10.))
    norm = gaussian_filter(ok.astype(float),(3.,10.))
    gain = lamp*norm/slow.clip(1.)
    gain[~ok|(gain<.55)|(gain>1.4)] = np.nan
    fp = correct(etalon)/gain
    pairs = []
    for left,right in zip(images[::2],images[1::2]):
        assert left[0].header["ESO SEQ NODPOS"]!=right[0].header["ESO SEQ NODPOS"]
        x,y = correct(left),correct(right)
        diff = (x-y)/gain
        # Poisson term plus a detector floor. The spectral tests use
        # additional correlated noise estimated from control wavelengths.
        var = (100.+(x.clip(0.)+y.clip(0.))/left[det].header["ESO DET CHIP GAIN"])/gain**2
        pairs.extend([(diff,var),(-diff,var)])
    return fp,pairs


def reduce(det,order,trace,fp,pairs,images,products,out):
    if order==8:
        # This partially illuminated order is absent from the archive 1D product.
        v = C*np.log(np.polyval(trace["Wavelength"][::-1],X+1)/1000.)
    else:
        v = products[1]["chips"][order,det][0]
    y0,st = [np.polyval(trace[k][::-1],X+1) for k in ("All","SlitPolyB")]
    y0 -= 1.
    b,c,tilt_error = tilt(fp,y0,st)
    for j,(frame,var) in enumerate(pairs):
        h = images[j][0].header
        binary = h["OBJECT"]=="NAME Luhman 16"
        nod = h["ESO SEQ NODPOS"]
        assert binary==(j>=2)
        # First guess in pixels from a 10 arcsec slit spanning ~176 rows.
        offset = (1 if nod=="B" else -1)*8.8*h["ESO SEQ NODTHROW"]-(8. if binary else 0.)
        left,right = (-16,31) if binary else (-16,17)
        d,y = column(frame,y0+offset,left,right)
        v2,_ = column(var,y0+offset,left,right)
        loc,w,beta,sep,params = profile(d,y,binary)
        centers = [loc,loc+sep] if binary else [loc]
        for k,(f,e,a,leak) in enumerate(extract(d,v2,y,centers,w,beta)):
            dy = centers[k]+offset
            shift = b*dy+c*dy**2
            u = np.interp(X-shift,X,v,left=np.nan,right=np.nan)
            key = f"{j}_{k}_{order}{det}"
            out[key] = np.array([u,f,e,a])
            assert np.isfinite(f).mean()>.85,key
            yield dict(key=key,frame=j,nod=nod,trace=k,chip=10*order+det,raw=h["ARCFILE"],
                       bvc=products[int(binary)]["bvc"],offset=dy[1024],fwhm=w[1024],
                       sep=sep[1024],beta=beta[1024],leak=np.nanmedian(leak),valid=np.isfinite(f).sum(),
                       sn=np.nanmedian(f/e),tilt=b[1024],static=st[1024],curvature=c[1024],
                       center_shift=shift[1024],tilt_error=tilt_error,**params)


if __name__=="__main__":
    products = [exposure(next(Path("data").glob("ADP*"+id+".fits"))) for id in ("019","001")]
    def raw(stamp):
        return [read(p) for p in sorted(D.glob(f"CRIRE.*T{stamp}*.fits.Z"))]
    images = raw("07_")
    assert len(images)==6
    for block,product in zip([images[:2],images[2:]],products):
        h = fits.getheader(next(Path("data").glob("ADP*"+product["id"]+".fits")))
        assert {f[0].header["ARCFILE"] for f in block}=={h[f"PROV{i+1}"] for i in range(len(block))}
    dark,flat = raw("09_3"),raw("09_13")
    assert len(dark)==len(flat)==3
    assert len({(f[0].header["ESO DET SEQ1 DIT"],f[0].header["ESO DET NDIT"])
                for f in flat+dark})==1
    etalon, = raw("09_19")
    lin,tw = [read(next(D.glob(f"M.CRIRES.{year}*fits"))) for year in (2024,2023)]
    rows,out = [],{}
    for det in (1,2,3):
        fp,pairs = detector(det,lin,flat,dark,etalon,images)
        for r in tw[det].data:
            order = int(r["Order"])
            if (order,det) in products[1]["chips"] or (order,det)==(8,2):
                rows.extend(reduce(det,order,r,fp,pairs,images,products,out))
                print(det,order,len(rows),flush=True)
    assert len(rows)==190
    pd.DataFrame(rows).to_csv("eso_split.csv",index=False,float_format="%.10g")
    np.savez_compressed("eso_split.npz",**out)
