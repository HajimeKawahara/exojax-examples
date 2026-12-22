"""Predict a held-out interval in eight Hosokawa et al. methane cell spectra."""

from hashlib import sha1
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.special import voigt_profile

from blends import methane,strength
from catalog import C,partition,strengths
from exojax.database.core.broadening import doppler_sigma

CENTER = 1.e4/1.62739
DIR = Path("data/gascell")
# Harmonic means of the eight thermocouple readings in each run at f487308.
T = [[296.5875,502.4659,701.7908,1000.8855],[297.0374,504.5852,704.1957,1000.9540]]
P0 = .423


def observed():
    manifest = json.loads((DIR/"tree.json").read_text())
    assert manifest["sha"]=="f487308da3ed9d15beff83b86974e23366759e1e"
    hashes = {Path(r["path"]).name:r["sha"] for r in manifest["tree"]}
    for i,(vmr,path,sealed) in enumerate([(1.,49.7,296.75),(.0981,248.5,294.55)]):
        for j,nominal in enumerate((297,500,700,1000)):
            suffix = ("01" if i else "1")+f"_T{nominal}K_IntensityNorm.dat"
            f, = DIR.glob("*_VMR"+suffix)
            b = f.read_bytes()
            assert sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==hashes[f.name]
            y = np.loadtxt(f,skiprows=1)
            if nominal>=700:
                y,duplicate = np.split(y,2)
                np.testing.assert_array_equal(y,duplicate)
            x = 1.e7/y[::-1,0]
            flux = y[::-1,1]
            assert np.all(np.diff(x)>0.) and flux.min()>0.
            p = P0*T[i][j]/sealed/1.01325
            column = P0*1.e-1*path*vmr/(1.380649e-23*sealed)
            keep = (x>6137.5)&(x<6153.5)
            yield dict(file=f.name,vmr=vmr,nominal=nominal,temp=T[i][j],atm=p,column=column),x[keep],-np.log(flux[keep])


def lines(version):
    if version=="MM":
        z = np.load("data/CH4_61.npz")
        keep = (z["nu"]>6134)&(z["nu"]<6157)
        d = pd.DataFrame({k:z[k][keep] for k in z.files})
        pf = partition("data/exomol/12C-1H4__MM")
        def calc(t):
            return strengths(t,d.A.values,d.g.values,d.nu.values,d.el.values,pf)
    else:
        assert version=="HITEMP"
        d = methane()
        d = d[d.wav.between(6134.,6157.)].copy()
        d["nu"],d["el"] = d.wav,d.El
        def calc(t):
            return strength(d,t)
    for temp in [t for series in T for t in series]+[1300.]:
        d[str(temp)] = calc(temp)
    return d


def prediction(x,d,info):
    t,vmr,p = [info[k] for k in ("temp","vmr","atm")]
    s = d[str(t)].to_numpy()*info["column"]
    nu = d.nu.to_numpy()
    sigma = np.asarray(doppler_sigma(nu,t,16.0313))
    # Common widths make this primarily a position and intensity test.
    # Use the Table 5 medians for the two measured J=6 lines.
    width = np.full(len(d),p*((1.-vmr)*.06*(296./t)**.5+vmr*.077*(296./t)**.7))
    for center,foreign,n,self_width,m,scale in [(6145.63902,.059,.41,.077,.65,.98),
                                                (6145.47277,.056,.21,.080,.75,.97)]:
        match = (abs(nu-center)<.005)&(abs(d.el.to_numpy()-220.)<1.)
        assert match.sum()<=1
        width[match] = p*((1.-vmr)*foreign*(296./t)**n+vmr*self_width*(296./t)**m)
        s[match] *= scale
    out = {}
    for label,subset in [("high",d.el>=1800.),("low",d.el<1800.)]:
        y = np.zeros(len(x))
        indices = np.flatnonzero(subset)
        for idx in np.array_split(indices,len(indices)//512+1):
            y += voigt_profile(x[:,None]-nu[idx],sigma[idx],width[idx])@s[idx]
        out[label] = CubicSpline(x,y)
    return out


def fit(x,y,components,degree,reference=None):
    train = (abs(x-CENTER)>1.3)&(x>x.min()+.1)&(x<x.max()-.1)
    basis = np.polynomial.legendre.legvander((x-6145.5)/8.,degree)
    def evaluate(p):
        return {k:p[1]*v(x+p[0]) for k,v in components.items()}
    def diff(p):
        return y-basis@p[2:]-sum(evaluate(p).values())
    if reference is None:
        result = least_squares(lambda p:diff(p)[train],np.r_[0.,1.,np.zeros(degree+1)],
                               bounds=(np.r_[-.05,.6,[-.2]*(degree+1)],
                                       np.r_[.05,1.4,[.2]*(degree+1)]),
                               loss="soft_l1",f_scale=.004)
        assert result.success
        pars = result.x
    else:
        pars = reference
    v = C*np.log(CENTER/(x+pars[0]))
    core,region = abs(v)<6.,abs(v)<50.
    r = diff(pars)
    signals = evaluate(pars)
    obs = y-basis@pars[2:]
    def rms(a):
        return np.mean(a*a)**.5
    metrics = dict(offset=pars[0],scale=pars[1],control=rms(r[train]),
                   center=r[core].mean(),observed=obs[core].mean(),rms=rms(r[region]),
                   high=signals["high"][core].mean(),low=signals["low"][core].mean(),
                   omit=rms((r+signals["high"])[region]))
    for i,p in enumerate(pars):
        metrics["p"+str(i)] = p
    prof = pd.DataFrame(dict(nu=x+pars[0],v=v,observed=obs,residual=r,**signals))
    return metrics,prof[abs(v)<105.]


if __name__=="__main__":
    name,version,*parent = sys.argv[1:]
    d = lines(version)
    if parent:
        ref = pd.read_csv("mceg/evidence/"+parent[0]+"_fits.csv")
    rows,profiles = [],[]
    for info,x,y in observed():
        comp = prediction(x,d,info)
        for degree in (2,5):
            prior = None
            if parent:
                mask = (ref.file==info["file"])&(ref.degree==degree)
                prior, = ref.loc[mask,["p"+str(i) for i in range(degree+3)]].to_numpy()
            result,prof = fit(x,y,comp,degree,prior)
            info1 = dict(**info,degree=degree)
            rows.append(dict(**info1,**result))
            profiles.append(prof.assign(**info1))
        print(info["file"],result["rms"],result["omit"],flush=True)
    pd.DataFrame(rows).to_csv(name+"_fits.csv",index=False,float_format="%.12g")
    pd.concat(profiles).to_csv(name+"_profiles.csv",index=False,float_format="%.12g")
    s = d[abs(d.nu-CENTER)<2.].nlargest(100,"1300.0")
    s.to_csv(name+"_lines.csv",index=False,float_format="%.12g")
