"""Keep the existing temporary ExoJAX snapshots in RAM for a multi-band fit."""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from trial import digest
from hitran import ranges


def retain(band,path):
    out = Path(os.environ["MCEG_RESULT"])
    src = Path(path)
    assert src.parent==Path("/dev/shm") and src.name.startswith("wasp107-"+band+"-")
    gases = ("H2O","CH4","CO","13CO","C18O","CO2")+(("SO2",) if band=="long" else ())
    assert all((src/g/"result.json").is_file() for g in gases)
    folder = Path(tempfile.mkdtemp(dir=src.parent,prefix="wasp107-joint-"+band+"-"))
    info = {}
    for g in gases:
        metrics = json.loads((src/g/"result.json").read_text())["metrics"]
        target = folder/(g+".npz")
        os.link(src/g/"mdb.npz",target)
        with np.load(target) as f:
            v = f["nu_lines"]
            assert len(v)==metrics["lines"]["value"] and v.min()>=ranges[band][0] and v.max()<=ranges[band][1]
        info[g] = dict(sha256=digest(target),metrics=metrics)
    report = dict(folder=str(folder),band=band,files=info)
    out.with_name("snapshots.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="RAM links to existing standard ExoJAX catalog snapshots. Rebuild from the original catalog inputs when absent.",
            metrics=dict(count=dict(value=len(info),unit="snapshots")))))


if __name__=="__main__":
    retain(*sys.argv[1:])
