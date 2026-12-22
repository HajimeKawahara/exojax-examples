"""Register the ESO T4.5 spectrum on control lines in two detector segments."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from analog_velocity import SPIN,STEP,kernel,peak,scores
from k_register import C,atmosphere,metadata,sampler,spectra
from t6_trace import Column


def inputs():
    path, = Path("data").glob("T4_ADP*.fits")
    meta = metadata(path)
    obs = pd.read_csv("data/eso_K_cool.csv")
    row, = obs[obs.dp_id.str.replace(":","_")==path.stem[3:]].itertuples()
    assert meta["star"]==row.target_name and meta["power"]==row.em_res_power
    assert row.t_min<meta["mjd"]<row.t_max
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    return meta,centers,{i:(x,y,e) for i,x,y,e,_ in spectra(path) if i in [7,8]}


def grid(o):
    h = C*np.log(1.e4/o.grid[::-1])
    np.testing.assert_allclose(np.diff(h),STEP,atol=1.e-6)
    return h


def register():
    meta,centers,data = inputs()
    o = Column(dict(np.load("data/t6Gas82.npz")))
    h = grid(o)
    sky = {}
    for i,(x,y,e) in data.items():
        u,z = atmosphere(x[0],x[-1])
        a = sampler(x,u,meta["power"])(np.exp(-z.sum(0)))
        t = np.where(a>.92,a,np.nan)
        sky[i] = np.exp(x/C),y/t,(e/t)**2,None,None,None,None,None,y
    for gas in ("all","water","methane","no_nh3"):
        b = o.bg
        p = b["cia"]+b["cloud"]/100.
        if gas!="methane":
            p = p+5.e-4*b["h2o"]
        # The trace grids are per ppm, while the water grid is per mole fraction.
        if gas!="water":
            p = p+250.*b["ch4"]
        if gas=="all":
            p = p+10.*b["current"]
        f = gaussian_filter1d(o.emit(p)[::-1],C/meta["power"]/2.35482/STEP)
        m = np.array([np.log(np.convolve(f,kernel(v),"same")) for v in SPIN])
        model = h,m-gaussian_filter1d(m,130./STEP,axis=1,mode="nearest")
        curves = []
        for i,spec in sky.items():
            n,d = scores(spec,meta["bvc"],C*np.log(centers),model)
            curves.append(d)
            yield dict(**meta,template=gas,chip=i,pixels=n,**peak(d))
        yield dict(**meta,template=gas,chip=-1,pixels=0,**peak(np.mean(curves,axis=0)))


if __name__=="__main__":
    d = pd.DataFrame(register())
    print(d[["template","chip","pixels","rv","spin","corr","contrast"]].round(3).to_string(index=False))
    d.to_csv("cold_velocity.csv",index=False,float_format="%.10g")
