"""Use the ExoJAX MgSiO3 database and compare both cloud interfaces."""
import json
import os
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np

from exojax.database.pardb import PdbCloud
from exojax.opacity.opacont import OpaMie
from grid import ROOT, geometry
from trial import digest

REF = Path.home()/"exojax/documents/tutorials/.database/particulates/virga/MgSiO3.refrind"
WIDTH = 1.5


def database(folder):
    p = PdbCloud("MgSiO3",nurange=[730.,9400.],path=folder,download=False,refrind_path=REF)
    np.testing.assert_allclose(p.refraction_index_wavenumber*p.refraction_index_wavelength_nm,1.e7)
    return p


def components(art,p,rg):
    # Convert a dust mass fraction to a number fraction relative to the
    # gas using the ratio of the two ExoJAX layer functions at unit inputs.
    one = jnp.ones_like(art.pressure)
    xs = OpaMie(p,art.nu_grid).mieparams_vector(rg,WIDTH)[0]
    mass = art.opacity_profile_cloud_lognormal(jnp.ones(1),p.condensate_substance_density,
                                              one,rg,WIDTH,one)
    count = art.opacity_profile_xs(jnp.ones(1),one,one,one)
    return xs,(mass/count)[:,0]


def generate(dest):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    p = database(dest.parent)
    p.generate_miegrid(sigmagmin=1.25,sigmagmax=2.,Nsigmag=3,
                       log_rg_min=-6.,log_rg_max=-3.5,Nrg=11)
    p.load_miegrid()
    np.testing.assert_allclose(p.sigmag_arr[1],WIDTH)
    nu = np.geomspace(760.,9300.,2048)
    art = geometry(nu,48)
    gravity = jnp.linspace(190.,350.,48)
    mu = jnp.linspace(2.3,3.5,48)
    dust = jnp.geomspace(1.e-10,1.e-5,48)
    rows = {}
    for rg in p.rg_arr[1:-1]:
        xs,number = components(art,p,rg)
        assert np.min(xs)>0. and np.isfinite(xs).all()
        direct = art.opacity_profile_cloud_lognormal(xs,p.condensate_substance_density,
                                                    dust,rg,WIDTH,gravity)
        extra = art.opacity_profile_xs(xs,mu*number*dust,mu,gravity)
        np.testing.assert_allclose(direct,extra,rtol=2.e-12,atol=0.)
        rows[str(rg)] = dict(interface_error=float(abs(extra/direct-1.).max()),
            peak_um=float(1.e4/nu[np.argmax(xs)]))
    rg = p.rg_arr[4]
    opacity = OpaMie(p,nu)
    a,b = opacity.mieparams_vector(rg,WIDTH)[0],opacity.mieparams_vector_direct(rg,WIDTH)[0]
    error = float(abs(a/b-1.).max())
    print("ExoJAX grid vs direct at",rg,"cm",error,flush=True)
    np.testing.assert_allclose(a,b,rtol=1.e-6,atol=0.)
    dest.with_name("validation.json").write_text(json.dumps(rows,indent=2))
    dest.write_text(json.dumps(dict(summary="ExoJAX particle grid at fixed sizes. Mass and number interfaces agree for MgSiO3.",
            metrics=dict(grid_error=dict(value=error,unit="fraction")))))


if __name__=="__main__":
    source = ROOT/"particle/miepython-3.4.0-py3-none-any.whl"
    assert digest(source)=="bc8911be845ae9af84be03ed89eeb2ebce61a0aaa53b04460d30d8788b327445"
    with tempfile.TemporaryDirectory() as folder:
        with ZipFile(source) as wheel:
            wheel.extractall(folder)
        sys.path.insert(0,folder)
        os.environ["MIEPYTHON_USE_JIT"] = "1"
        generate(Path(os.environ["MCEG_RESULT"]))
