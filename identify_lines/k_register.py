"""Estimate CRIRES+ shifts and rotational widths outside the Table 4 orders."""

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import EarthLocation,SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers

from analog_velocity import CONTROL,bank,peak,scores
from dwarfs import C,spectra
from rr_science import atmosphere,sampler

iers.conf.auto_download = False
iers.earth_orientation_table.set(iers.IERS_A.open("data/finals2000A.all"))


def metadata(path):
    h = fits.getheader(path)
    site = EarthLocation.from_geodetic(h["ESO TEL GEOLON"],h["ESO TEL GEOLAT"],2640.)
    time = Time(.5*(h["MJD-OBS"]+h["MJD-END"]),format="mjd",location=site)
    star = SkyCoord(h["RA"],h["DEC"],unit="deg")
    bvc = star.radial_velocity_correction(obstime=time).to_value("km/s")
    return dict(star=h["OBJECT"],filename=path.name,mjd=time.mjd,power=h["SPEC_RES"],bvc=bvc)


def register():
    table = pd.read_csv("table4.csv")
    assert not set(table.order).intersection(CONTROL)
    centers = C*np.log(np.unique(np.r_[table.rest_um,pd.read_csv("anchors.csv").target]))
    models = {}
    for m in CONTROL:
        if m<99:
            grid,f = bank(m)
            u,z = atmosphere(grid[0],grid[-1])
            models[m] = (grid,f),u,np.exp(-z.sum(0))
    for path in sorted(Path("data").glob("K_ADP*.fits")):
        meta = metadata(path)
        curves = {}
        for i,x,y,e,_ in spectra(path):
            for m,(model,u,sky) in models.items():
                if x[0]>=u[-1] or x[-1]<=u[0]:
                    continue
                tr = sampler(x,u,meta["power"])(sky)
                a = np.where(tr>.94,tr,np.nan)
                flux = y/a
                # The velocity estimator uses the first three channels and
                # the transmission times flux in the last one.
                s = (np.exp(x/C),flux,(e/a)**2,None,None,None,None,None,y)
                result = scores(s,0.,centers,model)
                if result is not None:
                    n,d = result
                    curves[i,m] = d
                    yield dict(**meta,chip=i,order=m,pixels=n,**peak(d))
        if curves:
            both = peak(np.mean(list(curves.values()),axis=0))
            yield dict(**meta,chip=-1,order=-1,pixels=0,parts=len(curves),**both)


if __name__=="__main__":
    d = pd.DataFrame(register())
    d.to_csv("k_register.csv",index=False,float_format="%.10g")
    a = d[d.order==-1]
    print(a[["star","bvc","rv","spin","corr","parts"]].round(2).to_string(index=False))
