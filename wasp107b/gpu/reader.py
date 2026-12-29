"""Exercise the RADIS PyTables engine for ExoMol m0 widths without a disk cache."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from catalog import read

dest = Path(os.environ["MCEG_RESULT"])
with tempfile.TemporaryDirectory(dir="/dev/shm",prefix="wasp107-m0-") as folder:
    os.environ["HOME"] = os.environ["TMPDIR"] = folder
    db = read("CO2",2220.,2420.,1.e-32,Path(folder),engine="pytables")
    snap = db.to_snapshot()
    data = {"lines":len(snap.lines.nu_lines)}
    for field in ("alpha_ref","n_Texp"):
        v = np.asarray(getattr(snap,field))
        data[field] = dict(finite=int(np.isfinite(v).sum()),range=np.nanpercentile(v,[0,50,100]).tolist())
    print(data)
    dest.with_name("widths.json").write_text(json.dumps(data,indent=2))
    dest.write_text(json.dumps(dict(
        summary="CO2 PyTables widths inspected. Verify finite coverage before any use.",
        metrics=dict(nonfinite=dict(value=data["lines"]-data["alpha_ref"]["finite"],unit="lines")))))
