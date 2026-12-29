"""Test if the signed external forecast is confounded by an unocculted spot."""
import json
import os
from pathlib import Path

import numpy as np


def prepare():
    from astropy.io import fits
    import jax
    from forecast import ROOT, read
    from grid import wavenumber_grid
    from instruments import project
    from other import stellar

    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    wave,hot = stellar(4400)
    source = ROOT/"particle/spot3400.fits"
    cold,hdu = fits.getdata(source,header=True)
    assert hdu["PHXTEFF"]==3400. and hdu["PHXLOGG"]==4.5
    stars = [cold.astype(float)*wave**2,stellar(4000)[1]]
    data = {}
    for band in ("SOSS","F322W2","F444W"):
        if band=="SOSS":
            edges = read("shortExpansion/predictions.npz")["edges"]
            power = np.full(edges.shape[1],700.)
            order,hi = 3,9300.
        else:
            low,n = (2.45,100) if band=="F322W2" else (3.89,72)
            a = low+.015*np.arange(n+1)
            edges = np.array([a[:-1],a[1:]])
            power = np.polyval([3.35,-41.9,95.5,536.,-240.],edges.mean(0))
            order,hi = 40,4350.
        nu = wavenumber_grid(3300. if band=="SOSS" else 1860.,hi,1048576,xsmode="premodit")[0]
        ratio = np.stack([np.interp(1.e4/nu,wave,s) for s in stars],axis=1)
        ratio /= np.interp(1.e4/nu,wave,hot)[:,None]
        r = project(nu,ratio,edges,power,order=order,illumination=(wave,hot),smear=False)
        assert np.isfinite(r).all() and r.min()>0.
        data[band],data[band+"_edges"] = r,edges
        print(band,r.min(0),r.max(0),flush=True)
    np.savez(out.with_name("photons.npz"),**data)
    out.write_text(json.dumps(dict(summary="Model-only spot dilution for SOSS and NIRCam. Use as an additional veto.")))


def stress(table,edges,pair,axis,record):
    from visits import rebin, select
    from scipy.special import ndtr
    from transport import K
    a,b = select(table,pair,edges)
    # Same photon-weighted mask on all forecasts. Fraction refers to the
    # unocculted fraction of the visible disk. The chord is immaculate.
    ratio = rebin(dict(edges=table["edges"],spectra=table["spots"]),edges)
    sig = np.asarray(record["sigma"])[:,0]
    laws = {"zero":np.ones(len(a))}
    for temp,l,fractions in [(3400,0,(.025,.05,.075,.1)),(4000,1,(.05,.1,.2))]:
        for f in fractions:
            laws[f"{temp}_{f}"] = 1./(1.+f*(ratio[:,l]-1.))
    if "finer" in table:
        extra = dict(edges=table["edges"],spectra=table["finer"][:,:,None],names=table["fine_names"])
        x,y = select(extra,pair,edges)
        a,b = np.column_stack([a,x]),np.column_stack([b,y])
    scores = {}
    for name,v in laws.items():
        w = axis*v
        scores[name] = dict(upper=(w@a).max(),lower=(w@b).min())
    high = max(t["upper"] for t in scores.values())
    low = min(t["lower"] for t in scores.values())
    limit = high+K*sig.max()
    result = dict(cases=scores,limit=limit,worst=ndtr((low-limit)/sig).min())
    if "stats" in record:
        result.update(p=ndtr((high-record["stats"][0])/sig).max(),
                      pass_veto=bool(record["stats"][0]>limit))
    return result


if __name__=="__main__":
    prepare()
