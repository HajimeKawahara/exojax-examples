"""Choose an external falsifier using only the released G395H states."""
import json
import os
from pathlib import Path

import numpy as np

from transport import critical
from visits import BANDS, forecast, geometry, select

DRAFT = {
    "F322W2": "CH4step CH4sector+uniform",
    "F444W": "full_sulfurNative+full_sulfurMeans CH4step+full_CH4step+COcap+full_COcap+uniform+full_uniform",
    "SOSS": "uniform COcap",
    "MIRI": "CH4step CH4sector"
}


def challenge(band):
    edges,names,modes,x = forecast(band)
    grid = geometry(band,edges)
    w = grid.mean(0)
    degree,noise = BANDS[band][2:]
    err = np.full_like(w,noise)
    table = dict(edges=edges,names=names,spectra=x)
    tests = dict(draft=DRAFT[band],chemistry="full_sulfurMeans+full_sulfurNative uniform+full_uniform",
                 sampling="full_uniform uniform",loss="CH4step CH4sector",co="uniform COcap")
    if band=="MIRI":
        # The orthogonal veto uses at least ten degrees of freedom.
        tests["chemistry"] = "full_sulfurMeans uniform"
    rows = {}
    for k,pair in tests.items():
        a,b = select(table,pair.split(),grid)
        axes,v,laws,r = critical(w,err,a,b,degree)
        z = np.column_stack([v,a-a[:,:1],b-a[:,:1]])/err[:,None]
        s = np.linalg.svd(z,compute_uv=False)
        df = int(len(w)-np.sum(s>s.max()*1.e-10))
        values = np.asarray(r["power"])
        delta = float((b[:,0]-a[:,0])@axes[:,0])
        rows[k] = dict(pair=pair,nominal=values[0,0,0],worst=r["minimum"][0],
                       halves=r["minimum"][1],signed_gap=delta,veto_df=df)
    original = rows["draft"]["worst"]
    new = rows["chemistry"]
    key = "chemistry" if (band!="F444W" and new["veto_df"]>=10 and
                         new["worst"]>=max(.05,10.*original)) else "draft"
    return dict(pilot=rows,selected=key,pair=rows[key]["pair"])


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    design,metrics = {},{}
    for band in BANDS:
        d = design[band] = challenge(band)
        for label,row in d["pilot"].items():
            print(band,label,*[round(row[k],7) for k in ("nominal","worst","veto_df")],flush=True)
        print("Select",band,d["pair"],flush=True)
        metrics[band] = dict(value=d["pilot"][d["selected"]]["worst"],unit="probability before veto")
    out.with_name("design.json").write_text(json.dumps(design,indent=2))
    out.write_text(json.dumps(dict(summary="External test design from released G395H predictions only. No validation data.",metrics=metrics)))
