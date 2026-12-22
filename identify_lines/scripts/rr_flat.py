"""Measure the steep K order throughput edges using RRISA lamp flats."""

from io import BytesIO
from pathlib import Path
import tarfile

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

P = np.arange(2048)
# Approximate centers at the middle column and the slow curvature in rows.
CENTERS = {80:974,81:1061,82:1146,83:1228,86:1459,92:1867}
TRACE = np.interp(P,[0,100,160,400,700,1024,1300,1600,1820,1968,2047],
                   [-25,-6,3,7,8,0,-14,-38,-60,-78,-90])


def extract(path):
    with tarfile.open(path) as archive:
        for f in archive:
            if f.name.startswith("SDCK") and f.name.endswith(".flat_on.fits"):
                assert f.isfile() and f.size<70_000_000
                lamp = fits.getdata(BytesIO(archive.extractfile(f).read()))
            if f.name.startswith("SKY_SDCK") and f.name.endswith(".wvlsol_v1.fits"):
                assert f.isfile() and f.size<2_000_000
                h = fits.open(BytesIO(archive.extractfile(f).read()))
                assert 'spec1 = "1 71 ' in h[0].header["WAT2_001"]
                wave = h[0].data
    assert lamp.shape==(2048,2048) and wave.shape[1]==2048 and wave.shape[0]>=max(CENTERS)-70
    mid = np.nanmedian(lamp[:,1019:1030],axis=1)
    mask = mid>.1*np.percentile(mid,90)
    intervals = np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
    centers = intervals[np.diff(intervals).ravel()>25].mean(1)
    for m,y in CENTERS.items():
        center, = centers[abs(centers-y)<12]
        rows = np.rint(TRACE+center).astype(int)[None,:]+np.arange(-13,14)[:,None]
        flat = np.nanmedian(lamp[rows,P],axis=0)
        response = gaussian_filter1d(flat,9)
        g = response/np.median(response)
        assert np.isfinite(g).all()
        yield pd.DataFrame(dict(order=m,wave=wave[m-71],pixel=P,center=rows[13],flat=g))


def correct(spec,mode,m,civil,data):
    w,y,_,s,var,_,_,_,cont = spec
    if mode=="lamp":
        q = data.loc[civil,m]
        np.testing.assert_allclose(w,q.wave,rtol=1.e-5)
        response = q.flat.to_numpy()
    else:
        assert mode=="continuum"
        # SPEC_DIVIDE_CONT and TGT_SPEC share the science numerator.
        # Their ratio supplies the fitted throughput of the PLP standard.
        with np.errstate(invalid="ignore",divide="ignore"):
            response = s/cont
        response = response/np.nanmedian(response)
    good = np.isfinite(response)&(response>.21)&(P>75)&(P<2034)
    out = spec.copy()
    out[3] = s/np.where(good,response,np.nan)
    out[4] = var/np.where(good,response**2,np.nan)
    return out


def standard(spec,table,r,m,sky,R,smooth,edge=False):
    """Infer throughput from the measured A0V flux and modeled transmission."""
    from rr_science import C,sampler

    w,y,_,s,var,a,va,vega,_ = spec
    x = C*np.log(w)
    row, = table[(table.civil==r.civil)&(table.standard_id==r.standard_id)&
                 (table.order==m)&(table.part=="all")].itertuples()
    # The width uncertainty cut is already applied by resolution(). A
    # well-converged atmospheric fit can still supply the transmission.
    if not row.ok:
        assert row.success and row.bounds==0 and row.mad<.035
        print("Using only standard transmission",m,r.civil,r.standard_id,flush=True)
    u,z = sky
    # The shift and its slope were fitted on controls at pixels 85 to 2009.
    shift = row.shift+row.slope*(2*(x-x[85])/(x[2009]-x[85])-1)
    tr = sampler(x-shift,u,R)(np.exp(-np.array([row.water,row.ch4,row.co2,row.dry])@z))
    with np.errstate(invalid="ignore",divide="ignore"):
        response = a/(vega*tr)
        response /= np.nanmedian(response)
        threshold,first = (.06,8) if edge else (.15,75)
        keep = (np.isfinite(response)&(response>threshold)&(tr>.4)&(a>10*np.sqrt(va))
                &(P>first)&(P<2034))
        if smooth:
            z = np.interp(P,P[keep],np.log(response[keep]))
            response = np.exp(gaussian_filter1d(z,smooth))
        out = spec.copy()
        out[3] = s/np.where(keep,response,np.nan)
        out[4] = (var+va*(s/a)**2)/response**2
    return out


if __name__=="__main__":
    log = pd.read_csv("data/reduced_log.csv",low_memory=False)
    rows = []
    for path in sorted(Path("data").glob("cal_*.tar.gz")):
        civil = int(path.name[4:12])
        url, = log[(log.CIVIL==civil)&(log.FACILITY=="Gemini South")].CAL_URL.unique()
        d = pd.concat(extract(path))
        print(civil,len(d),d.groupby("order").flat.min().round(3).to_list(),flush=True)
        rows.append(d.assign(civil=civil,url=url))
    pd.concat(rows).to_csv("rr_lamp.csv",index=False,float_format="%.12g")
