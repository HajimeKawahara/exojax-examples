"""Check spatial defects in rectified 2018 IGRINS spectra with two row masks."""

from io import BytesIO
import tarfile

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter

from spring_slit import X,Y,moffat,shape,spectra

# Fixed exclusions based on two inspected visits. Order 81 is a control.
CUTS = {79:(0,34),81:(52,63),83:(52,63),110:(56,69)}
COLUMNS = {79:1172,81:181,83:1136,110:876}
DISCOVERY = ("SDCH_20180506_0049.tar.gz","SDCH_20180428_0041.tar.gz")


def wings(data,var,centers,width,beta,mask):
    # As in eso_split.extract, but allow the whole PSF core to be absent.
    # Require support in the unmasked PSF wings instead.
    y = np.broadcast_to(Y-50.,data.T.shape)
    psf = [moffat(y+50.-c[:,None],width[:,None],beta[:,None]) for c in centers]
    model = np.stack(psf+[np.ones_like(y),y/20.],axis=2)
    w = np.divide(1.,var.T,where=~mask.T,out=np.zeros_like(y))
    f = np.where(mask.T,0.,data.T)
    for i in range(3):
        b = model.transpose(0,2,1)*w[:,None,:]
        cov = np.linalg.pinv(b@model,hermitian=True,rcond=1.e-9)
        sol = (cov@b@f[...,None])[...,0]
        if i<2:
            pred = np.sum(model*sol[:,None,:],axis=2)
            w[abs(pred-f)>5*np.hypot(np.sqrt(var.T.clip(0.)),.04*abs(pred))] = 0.
    scale = np.sum(moffat(np.arange(-2,3),width[:,None],beta[:,None]),axis=1)
    for k in (0,1):
        power = ((w>0)*psf[k]**2).sum(1)/(psf[k]**2).sum(1)
        good = (power>=.08)&((w>0).sum(1)>16)&(cov[:,k,k]>0.)
        yield np.array([np.where(good,scale*z,np.nan)
                        for z in (sol[:,k],np.sqrt(cov[:,k,k].clip(0.)),power/scale)])


def frames(orders):
    log,data = spectra("rrSpring")
    original = np.load("data/rrSlit.npz")
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    for r in log.itertuples():
        with tarfile.open("data/rrisa/"+r.file) as archive:
            cubes = {}
            for item in archive:
                if not item.name.endswith((".spec2d.fits",".var2d.fits")):
                    continue
                assert item.isfile() and item.size<50_000_000
                band = item.name[3]
                cube = fits.getdata(BytesIO(archive.extractfile(item).read()))
                if item.name.endswith(".spec2d.fits"):
                    cubes[band] = cube
                    continue
                start = 98 if band=="H" else 71
                for m in orders:
                    if not start<=m<start+len(cube):
                        continue
                    d,var = cubes[band][m-start],cube[m-start]
                    invalid = ~np.isfinite(d+var)|(var<=0.)
                    geom = shape(d,data[m][r.Index,0],guard)[:3]
                    near = maximum_filter(invalid,size=(11,7))
                    ref = original[str(m)][r.Index]
                    yield r,m,data[m][r.Index],ref,d,var,geom,invalid,near
        print(r.file,flush=True)


def run():
    out = {key:{str(m):[] for m in CUTS} for key in ("rowCut","nearMask")}
    records,images = [],[]
    for r,m,_,ref,d,var,geom,invalid,near in frames(CUTS):
        lo,hi = CUTS[m]
        fixed = invalid|((Y[:,None]>=lo)&(Y[:,None]<=hi))
        key = dict(file=r.file,civil=r.civil,order=m,discovery=r.file in DISCOVERY)
        xx = abs(X-COLUMNS[m])<=20
        norm = np.nanmedian(d[:,xx],axis=1)
        z = d[:,xx]/np.where(norm>.06*np.nanmax(norm),norm,np.nan)[:,None]
        images.append(pd.DataFrame(dict(**key,pixel=np.repeat(X[xx],len(Y)),
            row=np.tile(Y,xx.sum()),flux=z.T.ravel(),
            invalid=invalid[:,xx].T.ravel(),excluded=near[:,xx].T.ravel())))
        for name,mask in [("same",invalid),("rowCut",fixed),("nearMask",near)]:
            v = np.array(list(wings(d,var,*geom,mask)))
            if name=="same":
                keep = np.isfinite(ref[:,:2]+v[:,:2])
                assert keep.sum()>4000
                np.testing.assert_allclose(v[:,:2][keep],ref[:,:2][keep],rtol=1.e-6,atol=.01)
            else:
                out[name][str(m)].append(v)
                for side in range(2):
                    records.append(dict(**key,side=side,mask=name,good=np.isfinite(v[side,0]).sum(),
                          retained=np.nanmedian(v[side,2]),near=np.isfinite(v[side,0,xx]).sum()))
    pd.DataFrame(records).to_csv("slit_quality.csv",index=False,float_format="%.9g")
    image = pd.concat(images).groupby(["order","discovery","pixel","row"])
    image.agg(flux=("flux","median"),n=("flux","count"),invalid=("invalid","sum"),
              excluded=("excluded","sum")).to_csv("slit_pixels.csv",float_format="%.9g")
    for k,d in out.items():
        assert all(len(v)==24 for v in d.values())
        np.savez_compressed(k+".npz",**d)


if __name__=="__main__":
    run()
