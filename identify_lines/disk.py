"""Rotate angle-dependent ExoJAX emergent intensities before instrumental smoothing."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from exojax.postproc.limb_darkening import ld_kipping
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.rt.rtransfer import initialize_gaussian_quadrature

# PL T-P, ExoMol CO in Yama et al., arXiv:2511.23018, Tables 2 and 3.
# Temperature, slope, log g, log cloud center, log P(tau=1), log VMRs,
# projected velocity and Kipping coefficients.
SOURCE = {
    "A": (1293.,.109,4.93,1.66,.76,-3.20,-3.47,-5.17,-7.27,16.21,.82,.43),
    "B": (1219.,.129,4.97,1.45,.55,-2.96,-3.25,-4.65,-7.08,27.65,.81,.36),
}


def rings(mus,weights,step,rotation,nphi=256):
    # Each annulus has a different spectrum. Distribute its azimuthal
    # velocities between the two nearest bins of the log wavelength grid.
    n = int(np.ceil(rotation/step))+1
    phi = (np.arange(nphi)+.5)*(2*np.pi/nphi)
    v = rotation*np.sqrt(1.-mus[:,None]**2)*np.cos(phi)/step+n
    i = v.astype(int)
    k = np.zeros((len(mus),2*n+1))
    j = np.arange(len(mus))[:,None]
    np.add.at(k,(j,i),1-(v-i))
    np.add.at(k,(j,i+1),v-i)
    return (2*mus*weights/nphi)[:,None]*k


def integrate(intensity,kernel):
    return sum(np.convolve(f,k,"same") for f,k in zip(intensity,kernel,strict=True))


def check():
    for step in (.75,.375,.1875):
        v = np.arange(-round(60/step),round(60/step)+1)*step
        ip = np.exp(-4*np.log(2)*(v/11.8)**2)
        ip /= ip.sum()
        for c,p in SOURCE.items():
            rotation = p[-3]
            for n in (8,12,24):
                mu,w = initialize_gaussian_quadrature(n*2)
                k = rings(mu,w,step,rotation)
                np.testing.assert_allclose(k,k[:,::-1],atol=1.e-14)
                np.testing.assert_allclose(k.sum(1),2*mu*w)
                np.testing.assert_allclose(rings(mu,w,step,0.)[:,1],2*mu*w)
                x = (np.arange(k.shape[1])-k.shape[1]//2)*step
                for label,(a,b) in [("uniform",(0.,0.)),("quadratic",ld_kipping(*p[-2:]))]:
                    a,b = float(a),float(b)
                    scale = 1-a/3.-b/6.
                    f = (1-a*(1-mu)-b*(1-mu)**2)/scale
                    moment = np.sum(f@k*x**2)
                    exact = rotation**2*(.25-7*a/60-b/15)/scale
                    assert -.000001 < moment-exact < .251*step**2
                    approx = integrate(f[:,None]*ip,k)
                    ref = np.asarray(convolve_rigid_rotation(ip,v,rotation,a,b))
                    np.testing.assert_allclose(approx.sum(),1.,atol=1.e-9)
                    yield dict(component=c,mu=n,step=step,law=label,variance=moment,
                               integral=exact,fraction=np.max(abs(approx-ref))/ref.max())


if __name__=="__main__":
    d = pd.DataFrame(check())
    d.to_csv("disk_check.csv",index=False,float_format="%.11g")
    print(d.groupby(["step","mu"]).fraction.max())
