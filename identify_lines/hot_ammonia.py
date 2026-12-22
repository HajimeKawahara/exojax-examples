"""Compare CoYuTe predictions to the 1300 K spectra of Barton et al. (2017)."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy.special import voigt_profile

from catalog import C,partition,strengths
from exojax.database.core.broadening import doppler_sigma

DX = .0025
GRID = np.arange(4050*400,5150*400)*DX
T = 1300.
CENTER = 1.e4/pd.read_csv("table4.csv").query("rest_um>1.9").rest_um.unique()


def bins(pair=False):
    """Use the same binned 1300 K background with both strong-line lists."""
    hist = {k:np.zeros_like(GRID) for k in ("weak","precise","other","old")}
    pf = partition("data/exomol/14N-1H3__CoYuTe")
    old = np.load("data/coyute.npz")["old"]
    def add(k,nu,s):
        f = (nu-GRID[0])/DX
        a = (f>=0)&(f<len(GRID)-1)
        i = f[a].astype(int)
        r = f[a]-i
        hist[k] += np.bincount(i,weights=s[a]*(1-r),minlength=len(GRID))
        hist[k] += np.bincount(i+1,weights=s[a]*r,minlength=len(GRID))
    if pair:
        lab = pd.read_csv("mceg/evidence/lab_lines.csv")
        for key in ("pair","four"):
            hist[key] = np.zeros_like(GRID)
    for b in ([45] if pair else range(40,52)):
        z = dict(np.load(f"data/NH3_{b}.npz"))
        def calc(nu,el):
            return strengths(T,z["A"],z["g"],nu,el,pf)
        s = calc(z["nu"],z["el"])
        for k,a in [("precise",z["unc"]<=.01),("other",z["unc"]>.01)]:
            add(k,z["nu"][a],s[a])
        el = old[z["l"]-1]
        nu = old[z["u"]-1]-el
        add("old",nu,calc(nu,el))
        if pair:
            for r in lab.itertuples():
                a = (z["u"]==r.u)&(z["l"]==r.l)
                assert a.sum()==1 and abs(nu[a][0]-r.old)<1.e-6
                key = "pair" if r.u in (1373115,1947768) else "four"
                add(key,nu[a],-s[a])
                add(key,z["nu"][a],s[a])
        w = np.load(f"data/NH3_{b}_weak.npz")
        add("weak",w["nu"],w["s"][w["temp"]==T][0])
        print("Block",b,flush=True)
    full = hist["precise"]+hist["other"]+hist["weak"]
    if pair:
        return dict(current=full,old=hist["old"]+hist["weak"],
                    back_two=full-hist["pair"],back_four=full-hist["four"],
                    back_six=full-hist["pair"]-hist["four"])
    return dict(current=full,old=hist["old"]+hist["weak"],no_other=full-hist["other"],
                no_precise=full-hist["precise"],no_weak=full-hist["weak"])


def highpass(y,dx):
    n = round(4*.65/dx)
    k = np.exp(-.5*(np.arange(-n,n+1)*dx/.65)**2)
    return y-fftconvolve(np.pad(y,n,mode="symmetric"),k/k.sum(),mode="valid")


def synthetic(hist,gamma,width,tri,p):
    v = DX*np.arange(-2400,2401)
    phi = voigt_profile(v,float(doppler_sigma(4600.,T,17.02655)),gamma)
    column = p*.1*53.8*.0994/(1.380649e-23*T)  # p in bar
    tau = fftconvolve(hist,phi,mode="same")*column
    kernel = np.sinc(v/width)**(2 if tri else 1)
    trans = 1.+fftconvolve(np.expm1(-tau),kernel/kernel.sum(),mode="same")
    return highpass(-np.log10(trans),DX)


def observed(tri,day):
    tag = "tri" if tri else "box"
    with ZipFile("data/S0022407316306173-mmc1.zip") as z:
        with z.open(f"Supp.Dat_updated/exp_1027C_{tag}_{day}.csv") as f:
            header = f.readline().decode()
            assert "log10" in header and "9.94%" in header and "1027C" in header
            p = float(header.split("mbar")[0].split()[-1])/1000.
            tab = pd.read_csv(f,header=None,dtype=str)
    x,y = [pd.to_numeric(tab[k],errors="coerce").to_numpy() for k in (0,1)]
    # Reject malformed low-frequency fields. Verify the test range separately.
    w = np.linspace(x[0],x[-1],len(x))
    a = (w>4055.)&(w<5145.)
    np.testing.assert_allclose(x[a],w[a],rtol=0.,atol=1.e-8)
    assert np.isfinite(y[a]).all() and np.max(abs(y[a]))<1.
    return w[a],highpass(y[a],w[1]-w[0]),p


def run():
    source = bins()
    fits,profiles = [],[]
    for tri in (False,True):
        for day in (1,2):
            x,y,p = observed(tri,day)
            ctrl = (x>4200)&(x<4900)
            for center in CENTER:
                ctrl &= abs(x-center)>2.5
            training = ctrl&(x.astype(int)%4!=0)
            test = ctrl&~training
            candidates = []
            for gamma in (.015,.025,.04,.06,.08,.10,.125):
                for width in (1+tri)*np.array([.03,.045,.06,.09,.12,.15,.18]):
                    v = synthetic(source["no_other"],gamma,width,tri,p)
                    for offset in np.arange(-20,21)*.005:
                        pred = np.interp(x[training]+offset,GRID,v)
                        scale = (pred@y[training])/(pred@pred)
                        candidates.append((np.std(y[training]-scale*pred),gamma,width,offset,scale))
            error,gamma,width,offset,scale = min(candidates)
            key = dict(day=day,apod="tri" if tri else "box")
            model = {k:scale*np.interp(x+offset,GRID,synthetic(h,gamma,width,tri,p))
                     for k,h in source.items()}
            fit = dict(**key,pressure=p,train=training.sum(),test=test.sum(),rms=error,
                       gamma=gamma,width=width,offset=offset,scale=scale)
            for k,a in model.items():
                fit[k] = np.std((y-a)[test])
            print(fit,flush=True)
            fits.append(fit)
            for c in CENTER:
                v = C*np.log(c/(x+offset))
                keep = abs(v)<=100.
                profiles.append(pd.DataFrame(dict(**key,target=1.e4/c,nu=x[keep]+offset,
                    v=v[keep],obs=y[keep],**{k:a[keep] for k,a in model.items()})))
    pd.DataFrame(fits).to_csv("nh_anchor_fit.csv",index=False,float_format="%.11g")
    pd.concat(profiles).to_csv("nh_anchor_profiles.csv",index=False,float_format="%.11g")


def pair_test():
    """Revert only selected positions at fixed intensities and calibration."""
    source = bins(True)
    rows = []
    for f in pd.read_csv("mceg/evidence/nh_anchor_fit.csv").itertuples():
        tri = f.apod=="tri"
        x,y,p = observed(tri,f.day)
        a = abs(C*np.log((1.e4/2.18466)/(x+f.offset)))<=55.
        x,y = x[a]+f.offset,y[a]
        for k,h in source.items():
            z = f.scale*synthetic(h,f.gamma,f.width,tri,p)
            for shift in (-.015,0.,.015):
                residual = y-np.interp(x+shift,GRID,z)
                rows.append(dict(day=f.day,apod=f.apod,model=k,shift=shift,
                                 rms=np.mean(residual**2)**.5))
    pd.DataFrame(rows).to_csv("nh_hot_pair.csv",index=False,float_format="%.11g")


if __name__=="__main__":
    pair_test() if "--pair" in sys.argv else run()
