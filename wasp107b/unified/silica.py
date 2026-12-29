"""Reformat the public Franta fused-silica table for ExoJAX PdbCloud."""
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import jax
import numpy as np
import yaml
from particle import PdbCloud, ROOT, WIDTH
from trial import digest


def silica(folder):
    return PdbCloud("SiO2",nurange=[640.,12110.],path=folder,download=False,
                    refrind_path=folder/"SiO2.refrind")


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    url = "https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/SiO2/nk/Franta.yml"
    table = subprocess.check_output(["curl","-fsSL","--retry","2","--max-time","60",url])
    doc = yaml.safe_load(table)
    assert "Fused silica" in doc["COMMENTS"] and doc["DATA"][0]["type"]=="tabulated nk"
    values = np.loadtxt(StringIO(doc["DATA"][0]["data"]))
    use = values[(values[:,0]>.7)&(values[:,0]<20.)][::-1]
    w,n,k = use.T
    assert (np.diff(w)<0).all() and (k>=0).all() and (n>0).all()
    np.savetxt(dest.with_name("SiO2.refrind"),np.c_[1+np.arange(len(use)),use])
    pdb = silica(dest.parent)
    np.testing.assert_allclose(pdb.refraction_index_wavenumber,1.e4/w)
    np.testing.assert_allclose(pdb.refraction_index,n+1j*k)
    pdb.generate_miegrid(sigmagmin=1.25,sigmagmax=2.,Nsigmag=3,
                         log_rg_min=-5.5,log_rg_max=-4.,Nrg=4)
    pdb.load_miegrid()
    np.testing.assert_allclose(pdb.sigmag_arr[1],WIDTH)
    assert np.isfinite(pdb.miegrid).all()
    record = dict(url=url,sha256=sha256(table).hexdigest(),note=doc["COMMENTS"],
                  points=len(use),density=pdb.condensate_substance_density)
    dest.with_name("material.json").write_text(json.dumps(record,indent=2))
    dest.write_text(json.dumps(dict(summary="Franta plate optical constants and standard ExoJAX SiO2 mass convention. Optical proxy only.")))


if __name__=="__main__":
    wheel = ROOT/"particle/miepython-3.4.0-py3-none-any.whl"
    assert digest(wheel)=="bc8911be845ae9af84be03ed89eeb2ebce61a0aaa53b04460d30d8788b327445"
    with tempfile.TemporaryDirectory() as folder:
        with ZipFile(wheel) as archive:
            archive.extractall(folder)
        sys.path.insert(0,folder)
        os.environ.update(MIEPYTHON_USE_JIT="1",NUMBA_CACHE_DIR=folder)
        run()
