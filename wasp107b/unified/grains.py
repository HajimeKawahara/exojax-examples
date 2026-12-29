"""Use the standard ExoJAX VIRGA reader, Mie builder and particle mass units."""
from pathlib import Path
import json
import os
import sys
import tempfile
from zipfile import ZipFile

import jax
import numpy as np

from particle import PdbCloud, REF, ROOT, WIDTH, components, geometry
from trial import digest

OTHER = ("Mg2SiO4","Fe","Al2O3")


def mineral(name, folder=None):
    folder = folder or (ROOT/"silicate" if name=="MgSiO3" else Path("work/unified/uGrains"))
    ref = REF.with_name(name+".refrind")
    pdb = PdbCloud(name,nurange=[640.,12110.],path=folder,download=False,refrind_path=ref)
    np.testing.assert_allclose(pdb.refraction_index_wavenumber*pdb.refraction_index_wavelength_nm,1.e7)
    return pdb


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    art = geometry(np.geomspace(650.,12100.,4096),48)
    report = {}
    for gas in ("MgSiO3",*OTHER):
        pdb = mineral(gas,None if gas=="MgSiO3" else dest.parent)
        if gas!="MgSiO3":
            pdb.generate_miegrid(sigmagmin=1.25,sigmagmax=2.,Nsigmag=3,
                                 log_rg_min=-5.5,log_rg_max=-4.,Nrg=4)
        pdb.load_miegrid()
        np.testing.assert_allclose(pdb.sigmag_arr[1],WIDTH)
        assert np.min(pdb.refraction_index_wavenumber)<650. and np.max(pdb.refraction_index_wavenumber)>12100.
        table = {}
        for r in pdb.rg_arr:
            xs,v = components(art,pdb,r)
            assert np.isfinite(xs).all() and xs.min()>0 and np.isfinite(v).all()
            table[float(r)] = dict(min=float(xs.min()),max=float(xs.max()))
        report[gas] = dict(input_sha256=digest(pdb.refrind_path), density=pdb.condensate_substance_density,
                           cross_sections=table)
        print(gas,len(table),flush=True)
    dest.with_name("materials.json").write_text(json.dumps(report,indent=2))
    dest.write_text(json.dumps(dict(summary="Standard ExoJAX Mie extinction tables for four candidate materials.",
                    metrics=dict(materials=dict(value=len(report),unit="count")))))


if __name__=="__main__":
    wheel = ROOT/"particle/miepython-3.4.0-py3-none-any.whl"
    assert digest(wheel)=="bc8911be845ae9af84be03ed89eeb2ebce61a0aaa53b04460d30d8788b327445"
    with tempfile.TemporaryDirectory() as folder:
        with ZipFile(wheel) as archive:
            archive.extractall(folder)
        sys.path.insert(0,folder)
        os.environ.update(MIEPYTHON_USE_JIT="1",NUMBA_CACHE_DIR=folder)
        run()
