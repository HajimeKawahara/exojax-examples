"""Freeze the seven reduced spectrum filenames using only the verified ZIP index."""
import json
import os
from pathlib import Path

from provenance import ROOT, verified


def select():
    target = Path(os.environ["MCEG_RESULT"])
    verified(ROOT/"visitIndex","metadata")
    index = json.loads((ROOT/"visitIndex/members.json").read_text())
    base = "FinalResults/FinalSpectra/"
    selected = {}
    for band in ("F322W2","F444W"):
        selected[band] = {"primary":base+"NIRCam_"+band+"_Fiducial_Eureka_Spectrum.txt"}
        for key in ("Pegasus","tshirt"):
            selected[band][key] = base+key+"_NIRCamSpectra/NIRCam_"+band+"_"+key+"_Spectrum.txt"
    selected["MIRI"] = dict(primary=base+"MIRI_LRS_Fiducial_Eureka_Spectrum.txt")
    names = {file for row in selected.values() for file in row.values()}
    assert len(names)==7 and all(0<index[k]<10000 for k in names)
    target.with_name("members.json").write_text(json.dumps(selected,indent=2))
    target.write_text(json.dumps(dict(summary="Seven named reduced spectra selected before any member access. Primary Eureka and two NIRCam reductions for sensitivity.",
                                      metrics=dict(tables=dict(value=len(names),unit="files")))))


if __name__=="__main__":
    select()
