"""Load archived HITRAN .par files with the ExoJAX parfile reader."""
import json
import os
from pathlib import Path
from shutil import copyfile
import sys
import tempfile

import numpy as np

from trial import digest

dest = Path(os.environ["MCEG_RESULT"])
band = sys.argv[1] if len(sys.argv)>1 else ""
base = Path("work/gpu/auxLines" if band else "work/minor")
if band in ("mid","additional"):
    import requests
    base = dest.parent
    lo,hi = (1860.,3700.) if band=="mid" else (760.,9300.)
    gases = {"SO2":"42"} if band=="mid" else {"SO":"146","PH3":"79"}
    index = {}
    for gas,code in gases.items():
        r = requests.get("https://hitran.org/lbl/api",
                         params=dict(iso_ids_list=code,numin=lo,numax=hi),timeout=180)
        r.raise_for_status()
        lines = r.content.splitlines()
        assert lines and all(len(line)==160 for line in lines)
        path = base/(band+gas+".par")
        path.write_bytes(r.content)
        index[gas] = dict(url=r.url,lines=len(lines),sha256=digest(path))
    (base/"sources.json").write_text(json.dumps(index,indent=2))
elif band:
    from hitran import ranges
    lo,hi = ranges[band]
    index = {Path(k).stem.removeprefix(band):v for k,v in
             json.loads((base/"sources.json").read_text()).items() if k.startswith(band)}
else:
    lo,hi = 1860.,3700.
    index = json.loads((base/"index.json").read_text())
metrics = {}
with tempfile.TemporaryDirectory() as folder:
    os.environ["HOME"] = folder
    from exojax.database import MdbHitemp
    for name, row in index.items():
        par = base / (band+name+".par")
        assert digest(par) == row["sha256"]
        staged = copyfile(par, Path(folder)/par.name)
        for isotope in ([2,3,4] if name=="CO2minor" else [1]):
            mol = "CO2" if name == "CO2minor" else name
            gas = mol+str(isotope) if isotope != 1 else name
            db = MdbHitemp(str(Path(folder)/mol), nurange=[lo,hi], isotope=isotope,
                           parfile=str(staged), engine="vaex", gpu_transfer=False)
            snap = db.to_snapshot()
            assert np.all(snap.isotope == isotope)
            print(gas, snap.meta.molmass, len(snap.lines.nu_lines))
            assert all(np.isfinite(x).all() for x in (snap.lines.line_strength_ref_original,
                       snap.gamma_air, snap.n_air, snap.meta.gQT))
            np.savez(dest.with_name(gas+".npz"), **vars(snap.meta), **vars(snap.lines),
                     isotope=snap.isotope, gamma_air=snap.gamma_air, n_air=snap.n_air,
                     uniqiso=snap.uniqiso)
            metrics[gas] = dict(value=len(snap.lines.nu_lines),unit="count")
dest.write_text(json.dumps(dict(
    summary="HITRAN minor absorbers loaded into ExoJAX. Test conditional blends.",
    metrics=metrics)))
