"""Send frozen spectra through independent and hypothetical observing configurations."""
import json
import os
from pathlib import Path

import jax
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.ndimage import median_filter
from scipy.sparse import csr_matrix

from detector import C, response_weights, star, velocities
from forecast import read
from observations import inputs


def project(nu,spectra,edges,resolution,order=5,temp=4400,smear=True,
            illumination=None,velocity_samples=9,aligned=False):
    """Integrate stellar photons and deficit in log wavelength through the ExoJAX IP."""
    wave = np.sqrt(edges[0]*edges[1])
    half = .5*np.log(edges[1]/edges[0])
    sigma = np.broadcast_to(1./(2.354820045*resolution),wave.shape)
    v,tw = velocities(velocity_samples) if smear else (np.zeros(1),np.ones(1))
    lam,flux = star(temp) if illumination is None else illumination
    photons = np.array([np.interp(1.e4/nu*np.exp(speed/C),lam,flux) for speed in v])
    if aligned:
        # Register each exposure in the planet frame. The stellar spectrum
        # still moves relative to the planet. Apply the same linear IP once.
        photons = (tw@photons)[None]
        v,tw = np.zeros(1),np.ones(1)
    nodes,weights = leggauss(order)
    wn = (1.e4/wave[:,None])*np.exp(half[:,None]*nodes)
    span = int(np.ceil((np.max(half+7*sigma)+max(abs(v))/C)/np.log(nu[1]/nu[0])))+1
    start = np.searchsorted(nu,1.e4/wave)-span
    assert min(start)>=0 and max(start)+2*span<=len(nu)
    result = np.empty((len(wave),2*span if spectra is None else spectra.shape[1]))
    batch = min(2048,max(8,600000//span))
    for i in range(0,len(wave),batch):
        k = slice(i,i+batch)
        ix = start[k,None]+np.arange(2*span)
        kernel = np.asarray(response_weights(nu[ix],wn[k],C*sigma[k],v,tw,photons[:,ix],weights))
        np.testing.assert_allclose(kernel.sum(1),1.,rtol=0.,atol=1.e-12)
        if spectra is None:
            result[k] = kernel
            continue
        # A sparse application permits sharing the response over all forecast states.
        left,right = ix.min(),ix.max()+1
        ip = csr_matrix((kernel.ravel(),ix.ravel()-left,np.arange(len(ix)+1)*2*span),
                        shape=(len(ix),right-left))
        result[k] = ip@spectra[left:right]
    return (start,result) if spectra is None else result


def nircam():
    arrays = []
    for low,n in ((2.45,100),(3.89,72)):
        edges = low+np.arange(n+1)*.015
        a = np.array([edges[:-1],edges[1:]])
        arrays.append(a[:,a[0]>=2.80])
    edges = np.column_stack(arrays)
    band = np.repeat([0,1],[a.shape[1] for a in arrays])
    # Greene et al. 2017 as given in the STScI NIRCam grism guide.
    r = np.polyval([3.35,-41.9,95.5,536.,-240.],edges.mean(0))
    return edges,r,band


def photon_grid(g,resolution):
    # Two samples per resolution element. Keep the real detector gap.
    # Match the measured variance per unit wavelength including adjacency.
    edges,errors = [],[]
    for det in (False,True):
        sel = g["d"]==det
        wave = g["wave"][sel]
        lo,hi = g["lo"][sel],g["hi"][sel]
        v = g["cov"][np.ix_(sel,sel)]
        # Remove coherent modes from a photon-equivalent budget and retain adjacent correlations.
        residual = v-g["shared"][sel]@g["shared"][sel].T
        power = residual.diagonal().copy()
        power[1:] += residual.diagonal(1)
        power[:-1] += residual.diagonal(1)
        density = median_filter(power*(hi-lo),size=51,mode="nearest")
        n = int(round(2*resolution*np.log(hi.max()/lo.min())))
        a = np.geomspace(lo.min(),hi.max(),n+1)
        edges.append(np.array([a[:-1],a[1:]]))
        errors.append(np.sqrt(np.interp(np.sqrt(a[:-1]*a[1:]),wave,density)/np.diff(a)))
    return np.column_stack(edges),np.concatenate(errors)


def main():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    high = read("fineIso/spectra.npz")
    nu = high.pop("nu")
    spectra = np.column_stack(list(high.values()))
    g = inputs()
    edges,r,band = nircam()
    data = dict(names=list(high),edges=edges,grism_R=r,band=band)
    for name,factor,shift,temp in (("reference",1.,0.,4400),("wide",.85,0.,4400),
                                  ("narrow",1.15,0.,4400),("blue",1.,-.0005,4400),
                                  ("red",1.,.0005,4400),("cool",1.,0.,4000)):
        data[name] = project(nu,spectra,edges+shift,r*factor,order=32,temp=temp)
    check = project(nu,spectra,edges,r,order=48)
    err = np.max(abs(check-data["reference"]))
    print("NIRCam quadrature change",err,"ppm",flush=True)
    assert err<.1
    np.savez(dest.with_name("nircam.npz"),**data)
    other = dict(names=list(high))
    for res in (300,950,2700,6000,12000,30000,100000):
        edges,noise = photon_grid(g,res)
        other["wave"+str(res)] = edges.mean(0)
        other["sigma"+str(res)] = noise
        other["depth"+str(res)] = project(nu,spectra,edges,res)
        if res in (30000,100000):
            other["static"+str(res)] = project(nu,spectra,edges,res,smear=False)
        print("R",res,edges.shape[1],"samples",np.median(noise)/np.sqrt(2),"ppm",flush=True)
    np.savez(dest.with_name("resolution.npz"),**other)
    dest.write_text(json.dumps(dict(summary="Spectral forecasts integrated on two NIRCam grids and a fixed photon budget. No new measurements.",
                                  metrics=dict(max_integration_change=dict(value=float(err),unit="ppm")))))


if __name__=="__main__":
    main()
