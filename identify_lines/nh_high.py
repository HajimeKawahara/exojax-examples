"""Check the unpublished high-frequency range of the 1300 K NH3 files."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy.special import voigt_profile

from hot_ammonia import C, DX, T, doppler_sigma, highpass, partition, strengths

E = "mceg/evidence/"
CENTERS = pd.read_csv("table4.csv").rest_um.unique()


def measures(f):
    with ZipFile("data/S0022407316306173-mmc1.zip") as archive:
        with archive.open(f"Supp.Dat_updated/exp_1027C_{f.apod}_{f.day}.csv") as data:
            header = data.readline().decode()
            assert "9.94%" in header and "1027C" in header
            assert float(header.split("mbar")[0].split()[-1])==round(1000*f.pressure,3)
            df = pd.read_csv(data,header=None,dtype=str)
    x,y = [pd.to_numeric(df[k],errors="coerce").to_numpy() for k in (0,1)]
    nu = np.linspace(x[0],x[-1],len(x))
    keep = nu>4400.
    bad = keep&((abs(x-nu)>1.e-8)|~np.isfinite(x+y)|(abs(y)>1.))
    # One malformed CSV record in the second triangular reduction.
    assert bad.sum()==int(f.day==2 and f.apod=="tri")
    if bad.any():
        assert abs(nu[bad].item()-6155.77117)<.001
    # Interpolate only to apply the finite high-pass filter. Exclude its full footprint.
    valid = keep&~bad
    filtered = highpass(np.interp(nu[keep],nu[valid],y[valid]),nu[1]-nu[0])
    use = abs(nu[keep]-6155.77117)>3.
    return nu[keep][use]+f.offset,filtered[use]


def spectra(b):
    grid = b*100+DX*np.arange(40000)
    with np.load(f"data/NH3_{b}.npz") as z:
        x = z["nu"]
        accurate = z["unc"]<=.01
        s = strengths(T,z["A"],z["g"],x,z["el"],partition("data/exomol/14N-1H3__CoYuTe"))
    def deposit(x,s):
        a = (x-grid[0])/DX
        j = np.floor(a).astype(int)
        ok = (j>=0)&(j<len(grid)-1)
        r = a[ok]-j[ok]
        return sum(np.bincount(j[ok]+i,weights=s[ok]*w,minlength=len(grid))
                   for i,w in enumerate([1.-r,r]))
    with np.load(f"data/NH3_{b}_weak.npz") as w:
        weak = deposit(w["nu"],w["s"][w["temp"]==T][0])
    precise = deposit(x[accurate],s[accurate])
    rest = deposit(x[~accurate],s[~accurate])
    return grid,dict(current=precise+rest+weak,no_other=precise+weak,no_precise=rest+weak)


def model(f,x,h,center):
    v = DX*np.arange(-2400,2401)
    # Use the K-band calibration unchanged except for the Doppler width.
    sigma = float(doppler_sigma(4600. if center<5500 else center,T,17.02655))
    tau = fftconvolve(h,voigt_profile(v,sigma,f.gamma),mode="same")
    tau *= f.pressure*.1*53.8*.0994/(1.380649e-23*T)
    kernel = np.sinc(v/f.width)**(1+(f.apod=="tri"))
    trans = 1.+fftconvolve(np.expm1(-tau),kernel/kernel.sum(),mode="same")
    return f.scale*highpass(-np.log10(trans),DX)


def compare():
    observations = [(f,*measures(f)) for f in pd.read_csv(E+"nh_anchor_fit.csv").itertuples()]
    fits,samples = [],[]
    for b in [45,56,57,61,65]:
        grid,library = spectra(b)
        targets = [t for t in CENTERS if grid.min()+6<1.e4/t<grid.max()-6]
        for f,wave,flux in observations:
            use = (wave>grid.min()+6)&(wave<grid.max()-6)
            x,y = wave[use],flux[use]
            ref = {n:model(f,grid,h,grid.mean()) for n,h in library.items()}
            pred = {n:np.interp(x,grid,a) for n,a in ref.items()}
            control = np.min(abs(x[:,None]-1.e4/CENTERS),axis=1)>2.5
            meta = dict(block=b,day=f.day,apod=f.apod)
            for n,z in pred.items():
                for t in [0.,*targets]:
                    sel = control if t==0. else abs(C*np.log(x*t/1.e4))<=55.
                    raw,base = y[sel],z[sel]
                    def gain(m):
                        return np.mean(m*(2*raw-m))
                    lags = [gain(np.interp(x[sel]+delta,grid,ref[n])) for delta in
                            np.r_[-4.:-.49:.05,.5:4.01:.05]]
                    fits.append(dict(**meta,target=t,model=n,pixels=sel.sum(),obs=np.std(raw),
                                     expected=np.std(base),rms=np.std(raw-base),gain=gain(base),
                                     corr=np.corrcoef(raw,base)[0,1],better=np.mean(gain(base)>lags)))
            for t in targets:
                v = C*np.log(1.e4/(x*t))
                sel = abs(v)<=100.
                samples.append(pd.DataFrame(dict(**meta,target=t,nu=x[sel],v=v[sel],obs=y[sel],
                                **{n:a[sel] for n,a in pred.items()})))
    pd.DataFrame(fits).to_csv("nh_high_scores.csv",index=False,float_format="%.11g")
    pd.concat(samples).to_csv("nh_high_profiles.csv",index=False,float_format="%.11g")


if __name__=="__main__":
    compare()
