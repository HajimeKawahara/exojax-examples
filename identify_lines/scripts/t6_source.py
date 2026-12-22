"""Fit an effective thermal source to the unsmoothed Bobcat reference spectra."""

from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from t6_trace import C,Column,VERSIONS,calibrate,compare


def source(o):
    # The opacities stay on their original T-P grid. Fit only the source
    # temperature and gas columns to estimate differential line contrasts.
    # This is a surrogate for the synthetic spectra and is not a T-P retrieval.
    z = o.bg
    p = np.log(z["pressure"])
    nodes = np.linspace(p[0],p[-1],7)
    v = C*np.log(o.grid)
    scale = jnp.array([5.e-4,300.,10.])
    def spectrum(x,nh3):
        water,methane,ammonia = scale*jnp.exp(x[:3])
        tau = z["cia"]+water*z["h2o"]+methane*z["ch4"]+ammonia*nh3+3.e-4*z["co"]
        knots = 400.+jnp.cumsum(jnp.exp(x[4:])*100.)
        t = jnp.interp(p,nodes,knots)
        f = o.art.run(tau,t)
        # Convert spectral flux per inverse cm in cgs to W m^-2 m^-1.
        y = jnp.log(f*1.e7/(1.e4/o.grid)**2)
        return jnp.interp(v+x[3],v,y)
    return jax.jit(spectrum),jax.jit(jax.jacfwd(spectrum))


def train(o,teff,bobcat,centers,version,model):
    v = C*np.log(o.grid)
    w = 1.e4/o.grid
    y = np.log(np.interp(w,*bobcat))
    keep = (v>v.min()+85)&(v<v.max()-85)
    for t in centers:
        keep &= abs(C*np.log(w/t))>100.
    disp = np.floor((v-v.min())/140).astype(int)
    valid = keep&(disp%4==2)
    use = keep&~valid
    start = np.r_[np.zeros(4),np.log([2.,.5,.7,1.,1.4,2.,2.5])]
    prior = np.r_[[.65,.65,1.5,.4],np.full(7,.75)]
    lo = np.r_[np.log([.2,.1,.05]),-1.,np.full(7,-3.)]
    hi = np.r_[np.log([3.,2.,10.]),1.,np.full(7,np.log(5.))]
    def loss(x):
        r = np.asarray(model[0](x,o.bg[version]))-y
        return np.r_[r[use]/.04,(x-start)/prior]
    def jac(x):
        return np.vstack([np.asarray(model[1](x,o.bg[version]))[use]/.04,np.diag(1./prior)])
    fit = least_squares(loss,start,jac=jac,loss="soft_l1",bounds=(lo,hi),ftol=1.e-6)
    assert fit.success,fit.message
    x = fit.x
    base = np.asarray(model[0](x,o.bg[version]))
    a,b,c = np.array([500.,300.,10.])*np.exp(x[:3])
    row = dict(order=o.m,teff=teff,version=version,train=use.sum(),controls=valid.sum(),
               rms=np.std((y-base)[valid]),mad=np.median(abs(y-base)[valid]),
               water=a,methane=b,ammonia=c,dv=x[3],bounds=np.sum(abs(fit.active_mask)),
               **{f"T{i}":t for i,t in enumerate(400+100*np.cumsum(np.exp(x[4:])))})
    x[3] = 0.
    delta = np.expm1(np.asarray(model[0](x,o.bg["current"])-model[0](x,o.bg[version])))
    return row,delta


if __name__=="__main__":
    centers = pd.read_csv("table4.csv").rest_um.values
    profile,rows,tests = [],[],[]
    with ZipFile("data/tannock.zip") as z:
        for m in (81,82):
            o = Column(dict(np.load(f"data/t6Gas{m}.npz")))
            o.m = m
            model = source(o)
            file, = [n for n in z.namelist() if n.endswith(f"order_{m:03}.txt")]
            data = np.loadtxt(z.open(file),delimiter=",",unpack=True)
            for t0 in (1000,1100):
                b = np.loadtxt(z.open(f"Bobcat_Alternate_A_Model_teff{t0}logg5.txt"))[::-1].T
                fit = calibrate(data,b,centers)
                for name in VERSIONS:
                    row,change = train(o,t0,b,centers,name,model)
                    rows.append(row)
                    print(m,t0,name,row["mad"],row["ammonia"],flush=True)
                    if name=="current":
                        continue
                    key = dict(order=m,teff=t0,version=name,target=2.18466)
                    stats,samples = compare(o,key["target"],data,fit,change)
                    tests.append(dict(**key,**stats))
                    profile.append(samples.assign(**key))
    for label,d in [("calibration",pd.DataFrame(rows)),("tests",pd.DataFrame(tests)),
                    ("profiles",pd.concat(profile))]:
        d.to_csv("source_"+label+".csv",index=False,float_format="%.10g")
