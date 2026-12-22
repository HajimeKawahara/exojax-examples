"""Difference adjacent CRIRES nods and extract both sources at each pointing."""

from io import BytesIO
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
from astropy.coordinates import EarthLocation,SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
from scipy.optimize import least_squares

from eso_split import C,extract,moffat

E = Path("mceg/evidence")
X = np.arange(1024)
iers.conf.auto_download = False


def read(name):
    p = Path("data/old_crires")/(name.replace(":","_")+".fits.Z")
    raw = subprocess.check_output(["uncompress","-c",p])
    f = fits.open(BytesIO(raw))
    assert len(f)==5
    # Astropy normalizes two non-standard legacy header cards. Check the
    # original big-endian words, including the padded header, before parsing.
    for h in f:
        a = h.fileinfo()
        b = raw[a["hdrLoc"]:a["datLoc"]+a["datSpan"]]
        assert "CHECKSUM" in h.header and int(np.frombuffer(b,">u4").sum())%(2**32-1)==0,p
        assert h.verify_datasum()==1,p
    assert f[0].header["ARCFILE"]==name+".fits"
    return f,p.stat().st_size


def metadata(f,r):
    h = f[0].header
    assert h["ESO OBS PROG ID"]==r.prog_id
    assert abs(h["MJD-OBS"]-r.mjd_obs)<.00001
    site = EarthLocation.from_geodetic(*(h["ESO TEL "+k] for k in ("GEOLON","GEOLAT","GEOELEV")))
    t = Time(h["MJD-OBS"]+h["EXPTIME"]/172800.,format="mjd")
    bvc = SkyCoord(h["RA"],h["DEC"],unit="deg").radial_velocity_correction(
        obstime=t,location=site).to_value("km/s")
    return dict(file=r.dp_id,visit=r.visit,pair=r.pair,bvc=bvc,nod=h["ESO SEQ NODPOS"],
                setup=h["ESO INS WLEN CWLEN"],offset=h["ESO SEQ CUMOFFSETY"],
                angle=h["ESO INS1 DROT POSANG"],seeing=r.tel_ambi_fwhm_start,
                program=r.prog_id)


def fit_profile(image,y,mask,chip,spatial):
    # Initialize the spatial drift from broad strips of the pilot frames.
    # Learn the actual slope from the individual profile fits.
    slope = [-4.,-4.,-1.6,-10.][chip-1]
    first = -7.
    def solve(cols,start):
        v = np.nanmedian(image[cols],axis=0)
        v -= np.nanmedian(v[abs(y)>35])
        peak = np.nanmax(v)
        if not peak>0.:
            return None
        v /= peak
        ok = np.isfinite(v)
        if ok.sum()<.75*len(v):
            return None
        def loss(p):
            a,s,w,b,h,k,f,g = p
            pred = h*moffat(y-a,w,b)+k*moffat(y-a-s,w,b)+f+g*y/50.
            return (pred-v)[ok]
        q = least_squares(loss,start,bounds=([-30,8,2,1,.08,.08,-.4,-.4],
                                             [10,21,22,9,1.5,1.5,.4,.4]),
                          f_scale=.035,loss="soft_l1")
        return q.x,np.median(abs(q.fun))
    trial = [solve(mask,[first+j,14.,8.,2.,.77,.91,0.,0.]) for j in (0.,-5.,5.)]
    p,error = min(trial,key=lambda q:q[1])
    values = []
    for cols in np.array_split(X,12):
        use = cols if spatial else cols[mask[cols]]
        if len(use)<36:
            continue
        seed = p.copy()
        seed[0] = np.clip(p[0]+slope*(use.mean()-X[mask].mean())/1024.,-29.,9.)
        fit = solve(use,seed)
        if fit is None:
            continue
        (a,s,w,b,*_),err = fit
        if err<.07 and abs(a-seed[0])<3 and abs(s-p[1])<2 and abs(w-p[2])<4:
            values.append([use.mean(),a,s,w,b])
    if len(values)<3:
        values = [[512,*p[:4]]]
    u,*v = np.array(values).T
    # Extrapolate the centroid through masked ends. Freezing the last
    # unmasked centroid loses the trace on chip 4, which drifts ten rows.
    t = X/1024.-.5
    def position(b,x):
        return b[0]+b[1]*x
    def error_at(b):
        return np.r_[position(b,t[np.rint(u).astype(int)])-v[0],.2*(b[1]-slope)]
    sol = least_squares(error_at,[p[0],slope],loss="soft_l1",f_scale=.14)
    loc = position(sol.x,t)
    sep,width,beta = [np.interp(X,u,a) for a in v[1:]]
    return [loc,loc+sep],width,beta,dict(separation=np.median(sep),center=np.median(loc),
               residual=np.median(abs(sol.fun[:-1])),
               width=np.median(width),beta=np.median(beta),drift=np.ptp(loc),error=error,
               bins=len(values),ratio=p[4]/p[5])


def response(frames,i,setup):
    assert all(f[0].header["ESO DPR TYPE"]=="FLAT" and
               abs(f[0].header["ESO INS WLEN CWLEN"]-setup)<.05 for f in frames)
    stack = np.array([f[i].data.astype(float) for f in frames])
    unit = np.nanmedian(stack[:,150:408,80:890],axis=(1,2))
    assert (unit>500).all()
    z = stack/unit[:,None,None]
    y = np.nanmedian(z,axis=0)
    ok = (y>.36)&(y<1.75)&(np.nanmedian(abs(z-y),axis=0)<.06)
    return np.where(ok,y,np.nan)


def pair(data,flat,sites,i,spatial):
    a,b = data
    h = a[i].header
    wave = np.linspace(*(h["ESO INS WLEN "+k] for k in ("STRT","END")),len(X))/1000.
    train = (X>19)&(X<1005)
    for t in sites:
        train &= abs(C*np.log(wave/t)-22.)>170.
    gain,ron = h["ESO DET CHIP GAIN"],h["ESO DET CHIP RON"]
    u,v = a[i].data.astype(float),b[i].data.astype(float)
    diff = (u-v)/flat
    # Use a lower noise bound for rejection. Off-window residuals set the
    # final covariance in the spectral comparison.
    var = ((u.clip(0.)+v.clip(0.))/gain+2*(ron/gain)**2)/flat**2
    for j,frame in enumerate(data):
        offset = frame[0].header["ESO SEQ CUMOFFSETY"]
        mid = int(np.rint([300,298,285,276][i-1]-offset))
        y = np.arange(-50,51)
        image = (1-2*j)*diff[mid+y].T
        noise = var[mid+y].T
        centers,width,beta,info = fit_profile(image,y,train,i,spatial)
        info["center"] += mid
        for k,(f,e,ap,leak) in enumerate(extract(image,noise,np.broadcast_to(y,image.shape),
                                                 centers,width,beta)):
            valid = np.isfinite(f+e)&(e>0)
            row = dict(**info,trace=k,chip=i,valid=valid.sum(),sn=np.nanmedian(f/e),
                       leak=np.nanmedian(leak),start=wave[0],end=wave[-1])
            yield j,row,np.stack([wave,f,e,ap])


def run(name,pairs,spatial):
    iers.earth_orientation_table.set(iers.IERS_A.open("data/finals2000A.all"))
    d = pd.read_csv(E/"classic_science.csv")
    flats = pd.read_csv(E/"classic_flats.csv")
    sites = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,2.303749])
    rows,arrays = [],{}
    for visit,g in d[d.pair.isin(pairs)].groupby("visit"):
        records = flats[flats.visit==visit]
        sources = [read(r.dp_id) for r in records.itertuples()]
        assert [s for _,s in sources]==records.bytes.tolist()
        cache = {}
        for num,group in g.groupby("pair"):
            data,meta = [],[]
            for r in group.itertuples():
                f,size = read(r.dp_id)
                data.append(f)
                meta.append(dict(**metadata(f,r),bytes=size))
            assert {m["nod"] for m in meta}=={"A","B"}
            for i in range(1,5):
                if i not in cache:
                    cache[i] = response([f for f,_ in sources],i,meta[0]["setup"])
                for j,row,spec in pair(data,cache[i],sites,i,spatial):
                    key = f"{num}_{j}_{i}_{row['trace']}"
                    rows.append(dict(**meta[j],**row,key=key))
                    arrays[key] = spec
            print(visit,num,len(rows),flush=True)
    assert len(arrays)==len(rows)==16*len(pairs)
    log = pd.DataFrame(rows)
    log.to_csv(name+".csv",index=False,float_format="%.11g")
    np.savez_compressed(name+".npz",**arrays)
    print(log.groupby(["setup","chip"])[["width","separation","sn","error","leak"]].median())


if __name__=="__main__":
    warnings.filterwarnings("ignore",category=RuntimeWarning,message="All-NaN slice encountered")
    run(sys.argv[1],list(map(int,sys.argv[3:])),sys.argv[2]=="spatial")
