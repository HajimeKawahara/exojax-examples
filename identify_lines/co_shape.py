"""Separate CO width, pressure shift and rotation effects at the overtone heads."""

import sys

import numpy as np
import pandas as pd
from scipy.special import voigt_profile

from disk import SOURCE,integrate,rings
from exojax.database.core.broadening import gamma_hitran,gamma_natural
from exojax.utils.constants import Patm
from k_column import CO,MMW,diatomic
from k_heads import C,ArtEmisPure,convolve_rigid_rotation,ld_kipping,score
from opacity import line_parameters

# Tan et al. (2022), doi:10.3847/1538-4365/ac83a6, Table 4.
# Each row gives a0 ... a3, b1 ... b4 for gamma_H2, n_H2, gamma_He, n_He.
PADE = np.array([
    [.08228,-.07411,.10795,.00211,-1.,1.53458,.03054,6.9468e-5],
    [.64438,.49261,-.0748,.0032,.69861,-.09569,.003,5.7852e-5],
    [.0809,.3641,-.04025,.00178,8.1769,-.9105,.0397,2.556e-6],
    [.5393,.1286,-.0129,.00175,.3146,-.0417,.00403,-6.589e-6]
])


def widths(m):
    powers = m[:,None]**np.arange(5)
    return (PADE[:,:4]@powers[:,:4].T)/(1.+PADE[:,4:]@powers[:,1:].T)


def opacity(c,z,art):
    t,p,x = z["temp"],z["pressure"],z["grid"]
    d,_ = diatomic(CO,x)
    nu,s,sigma,old = line_parameters(d,CO,t,p)
    g,n,h,k = widths(np.maximum(d.jl.values,d.ju.values))
    new = gamma_natural(d.A.values)[None,:]
    for w,a,f in [(g,n,.85),(h,k,.15)]:
        new = new+gamma_hitran(f*p[:,None],t[:,None],0.,a,w,0.)
    assert np.isfinite(new).all() and new.min()>0
    radius = np.select([d.S>=1.e-24,d.S>=1.e-25],[10.,4.],2.)
    i,j = np.where(abs(x[:,None]-nu)<radius)
    dist = x[i]-nu[j]
    logg,q = SOURCE[c][2],SOURCE[c][5]
    scale = np.asarray(art.opacity_profile_xs(np.ones((len(t),1)),np.ones(len(t)),MMW,10**logg))*10**q
    # The shifts are sensitivity tests in cm^-1 per atm for the gas mixture.
    # They are not measured positions of the high-J members.
    out = {}
    for key,law,shift in [("check",old,0.),("pade",new,0.),("red",old,-.005),
                          ("blue",old,.005),("pade_red",new,-.005),("pade_blue",new,.005)]:
        depth = np.zeros_like(z["co"])
        for layer,pressure in enumerate(p):
            y = voigt_profile(dist-shift*pressure/Patm,sigma[layer,j],law[layer,j])
            depth[layer] = np.bincount(i,weights=y*s[layer,j],minlength=len(x))
        out[key] = scale*depth
    np.testing.assert_allclose(out.pop("check"),z["co"],atol=2.e-12,rtol=1.e-9)
    near = np.argmin(abs(p-1.))
    status = pd.DataFrame(dict(component=c,nu=nu,jl=d.jl,ju=d.ju,pressure=p[near],
                               temp=t[near],old=old[near],pade=new[near],ratio=new[near]/old[near]))
    return out,status


def models(c,z):
    t,x = z["temp"],z["grid"]
    step = C*np.log(x[1]/x[0])
    art = ArtEmisPure(.003,40.,len(t),nu_grid=x,nstream=24)
    variants,status = opacity(c,z,art)
    rotation,a,b = SOURCE[c][-3:]
    kernel = rings(art.mus,art.weights,step,rotation)
    v = np.arange(-int(50./step),int(50./step)+1)*step
    rest = sum(z[k] for k in ("water","ch4","nh3","hf","cia","cloud"))
    spectra = {}
    for key,co in dict(disk=z["co"],**variants).items():
        intensity = np.asarray(art.run_intensity(rest+co,t))
        flux = (2*art.mus*art.weights)@intensity
        spectra[key] = integrate(intensity,kernel)
        spectra["ld_"+key] = convolve_rigid_rotation(flux,v,rotation,*ld_kipping(a,b))
    scale = np.quantile(spectra["disk"],.8)
    return C*np.log(1.e4/x[::-1]),{k:np.asarray(f[::-1])/scale for k,f in spectra.items()},status


if __name__=="__main__":
    name,prefix,m = sys.argv[1:]
    results,diagnostics = [],[]
    for c in "AB":
        grid,f,status = models(c,dict(np.load(f"data/{prefix}_{c}.npz")))
        with np.load(f"data/head{m}_{c}.npz") as previous:
            if prefix=="column"+m:
                np.testing.assert_allclose(f["disk"],previous["disk"],atol=1.e-10)
                np.testing.assert_allclose(f["ld_disk"],previous["quadratic"],atol=1.e-10)
        np.savez_compressed(f"{name}_{c}.npz",grid=grid,**f)
        diagnostics.append(status)
        results.append(score(c,int(m),grid,f,True))
        print(c,m,flush=True)
    pd.concat(diagnostics).to_csv(name+"_widths.csv",index=False,float_format="%.12g")
    for k,rows in zip(("fits","scores","samples"),zip(*results)):
        pd.concat(rows).to_csv(name+"_"+k+".csv",index=False,float_format="%.11g")
