"""Estimate L dwarf velocities outside all Table 4 orders."""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate

from analog_archive import ROOT,sample,observation
from check_atlas import C
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.rt.emis import ArtEmisPure
from rrisa import ORDERS

CONTROL = (74,75,80,84,89,91,105,107,108,109,111,112,113)
STEP = .75
SPIN = np.r_[2.,np.arange(4.,65.,2.),72.,80.]
RV = STEP*np.arange(-160,161)


@cache
def kernel(speed):
    v = STEP*np.arange(-120,121)
    k = np.asarray(convolve_rigid_rotation((v==0)*1.,v,speed))
    return k/k.sum()


def spectra():
    for r in sample().itertuples():
        path = ROOT/Path(r.FILENAME).with_suffix(".tar.gz")
        _,(_,s) = observation(path,r)
        yield r,dict(zip(ORDERS,s,strict=True))


def bank(m):
    with np.load(f"data/op_A{m}.npz") as z:
        grid = C*np.log(1.e4/z["grid"][::-1])
        np.testing.assert_allclose(np.diff(grid),STEP,atol=1.e-6)
        art = ArtEmisPure(.003,40.,len(z["temp"]),nu_grid=z["grid"],nstream=4)
        depth = z["cia"]+z["cloud"]/16.+5.e-4*z["h2o"]+3.e-4*z["co"]
        flux = np.asarray(art.run(depth,z["temp"]))[::-1]
    y = gaussian_filter1d(flux,C/45000./2.35482/STEP)
    models = np.array([np.log(np.convolve(y,kernel(v),"same")) for v in SPIN])
    return grid,models-gaussian_filter1d(models,130/STEP,axis=1,mode="nearest")


def scores(spec,bvc,centers,template):
    grid,m = template
    w,f,var,_,_,_,_,_,c = spec
    x = C*np.log(w)+bvc
    with np.errstate(invalid="ignore",divide="ignore"):
        t = c/f
        use = (t>.82)&(t<1.18)&(f>0)&(var>0)&(f/np.sqrt(var)>4)&np.isfinite(f+var)
    use &= (x>grid[0]+230)&(x<grid[-1]-230)
    for center in centers:
        use &= abs(x-center)>210.
    if use.sum()<180:
        return
    ix = np.rint((x[use]-grid[0])/STEP).astype(int)
    a = np.bincount(ix,minlength=len(grid)).astype(float)
    b = np.bincount(ix,np.log(f[use]),minlength=len(grid))
    ref = gaussian_filter1d(b,130/STEP)/gaussian_filter1d(a,130/STEP).clip(min=1.e-10)
    r = b-a*ref
    mad = np.median(abs(r[ix]))
    r = r.clip(-6.*mad,6.*mad)
    def cc(d,y):
        return correlate(d[None,:],y,mode="full",method="fft")[:,len(grid)-1-160:len(grid)+160][::-1]
    coeff = cc(r,m)/np.sqrt((r@r)*cc(a,m**2))
    assert np.isfinite(coeff).all()
    return use.sum(),coeff


def peak(d):
    j,k = np.unravel_index(d.argmax(),d.shape)
    rv = RV[k]
    if 0<k<len(RV)-1:
        a,b,c = d[j,k-1:k+2]
        rv += .5*STEP*(a-c)/(a-2*b+c)
    return dict(rv=rv,spin=SPIN[j],corr=d[j,k],contrast=d[j,k]-np.median(d[j]))


if __name__=="__main__":
    table = pd.read_csv("table4.csv")
    assert not set(CONTROL).intersection(table.order)
    centers = C*np.log(np.unique(np.r_[table.rest_um,pd.read_csv("anchors.csv").target]))
    templates = {m:bank(m) for m in CONTROL}
    orders,stars = [],[]
    for r,s in spectra():
        curves = {}
        for m,model in templates.items():
            result = scores(s[m],r.BVC,centers,model)
            if result is not None:
                n,d = result
                curves[m] = d
                orders.append(dict(name=r.NAME,order=m,n=n,**peak(d)))
        for band in ("H","K","HK"):
            selection = [d for m,d in curves.items() if ("H" if m>=99 else "K") in band]
            if not selection:
                continue
            values = peak(np.median(selection,axis=0))
            stars.append(dict(name=r.NAME,band=band,orders=len(selection),catalog=r.RV_VALUE,**values))
        print(r.NAME,stars[-1],flush=True)
    for k,rows in [("orders",orders),("velocities",stars)]:
        pd.DataFrame(rows).to_csv(f"analog_{k}.csv",index=False,float_format="%.10g")
