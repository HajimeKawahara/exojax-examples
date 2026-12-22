"""Select spectra before testing either H-band window with APOGEE."""

from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data/apogee")
ROOT = "https://dr17.sdss.org/sas/dr17/apogee/spectro/redux/dr17/visit/"


if __name__=="__main__":
    for k in ("19","20b"):
        assert pd.read_csv(D/f"apogTargets{k}.csv",comment="#").empty
    d = pd.read_csv(D/"apogNear17.csv",comment="#")
    d["abs_G"] = d.g+5*np.log10(d.plx)-10.
    assert ((d.plx>12)&(d.plx>8*d.eplx)&(d.abs_G>14.5)&(d.snr>12)).all()
    log = pd.read_csv(D/"apogVisitsIDs17.csv",comment="#")
    log = log.merge(d[["apogee_id","ra","dec","plx","abs_G","vhelio_avg"]],
                    on="apogee_id",validate="m:1")
    assert log.apogee_id.nunique()==len(d) and log.file.is_unique
    log["url"] = [f"{ROOT}{r.telescope}/{r.field}/{r.plate}/{r.mjd}/{r.file}"
                  for r in log.itertuples()]
    log = log.sort_values(["apogee_id","snr","file"],ascending=[True,False,True])
    log["primary"] = ~log.apogee_id.duplicated()
    log.to_csv("apogee_visits.csv",index=False)
    used = log[log.primary]
    print(len(log),len(used),used.snr.median(),abs(used.vhelio_avg).min())
