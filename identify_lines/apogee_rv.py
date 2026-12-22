"""Register individual APOGEE spectra against water and CO outside the test sites."""

from pathlib import Path
import sys

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from analog_velocity import C,STEP,bank,peak,scores

E = Path("mceg/evidence")
D = Path("data/apogee")
ORDERS = [107,108,109,111,112,113,114,115,116,117]
R = 22500.


def spectrum(r):
    with fits.open(D/r.file) as z:
        h = z[0].header
        assert h["OBJID"]==r.apogee_id and h["FIBERID"]==r.fiberid
        assert int(h["PLATE"])==r.plate and h["TELESCOP"]==r.telescope
        assert abs(h["JD-MID"]-r.jd)<.002
        assert all(z[k].data.shape==(3,4096) for k in range(1,9))
        f,e,flag,w,sky,es,tr,et = [z[k].data[::-1,::-1].astype(float) for k in range(1,9)]
    w *= 1.e-4
    bits = flag.astype(int)
    good = (bits&0x71ff)==0
    good &= np.isfinite(w+f+e+tr+sky)&(e>0)&(f>0)&(tr>.82)&(tr<1.18)
    return dict(w=w,f=f,e=e,bits=bits,sky=sky,tr=tr,good=good)


def templates():
    sigma = C*np.sqrt(1/R**2-1/45000.**2)/(STEP*2.35482)
    for m in ORDERS:
        x,y = bank(m)
        yield m,(x,gaussian_filter1d(y,sigma,axis=1))


def fit(r,library,centers):
    d = spectrum(r)
    w,f,e,t,g = [d[k].ravel() for k in ("w","f","e","tr","good")]
    s = (w,np.where(g,f,np.nan),e**2,None,None,None,None,None,t*f)
    rows,curves = [],{}
    for m,z in library.items():
        out = scores(s,r.bc,centers,z)
        if out is None:
            continue
        n,a = out
        rows.append(dict(file=r.file,order=m,n=n,**peak(a)))
        curves[m] = a
    def stack(ms):
        a = [v for m,v in curves.items() if m in ms]
        return peak(np.mean(a,axis=0)) if a else dict(rv=np.nan,spin=np.nan,corr=np.nan,contrast=np.nan)
    total = stack(ORDERS)
    vel = total["rv"]
    alt = [stack(set(ORDERS)-{m})["rv"] for m in curves]
    info = dict(file=r.file,name=r.apogee_id,bc=r.bc,snr=r.snr,**total,orders=len(rows),
                agree=sum(abs(v["rv"]-vel)<5. for v in rows),
                leave=max([abs(v-vel) for v in alt],default=np.nan))
    for part,ms in [("red",ORDERS[:3]),("middle",ORDERS[3:6]),("blue",ORDERS[6:])]:
        info.update({part+"_"+k:v for k,v in stack(ms).items()})
    return info,rows


if __name__=="__main__":
    name,pick = sys.argv[1:]
    visits = pd.read_csv(E/"apogee_visits.csv")
    visits = visits[visits.primary] if pick=="primary" else visits[~visits.primary]
    library = dict(templates())
    centers = C*np.log(np.unique(np.r_[pd.read_csv("table4.csv").rest_um,
                      pd.read_csv("anchors.csv").target,1.62739,1.51877]))
    details,summary = [],[]
    for r in visits.itertuples():
        if pick!="primary" and not (D/r.file).exists():
            continue
        a,b = fit(r,library,centers)
        summary.append(a)
        details.extend(b)
    d = pd.DataFrame(summary)
    d.to_csv(name+"_rv.csv",index=False,float_format="%.10g")
    pd.DataFrame(details).to_csv(name+"_orders.csv",index=False,float_format="%.10g")
    print(d[["name","snr","rv","spin","corr","agree","leave","red_rv","middle_rv","blue_rv"]].round(2))
