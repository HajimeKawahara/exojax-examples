"""Compare predictions on the already specified scalar axes. No rejection decisions."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from forecast import ROOT,read
from transport import critical,remove
from visits import BANDS,rebin,select
from transfer import tables


def project(band,table,grid,err,pair):
    a,b = select(table,pair,grid)
    w = grid.mean(0)
    axes,v,_,r = critical(w,err,a,b,BANDS[band][2])
    axis = axes[:,0]*r["ppm_factor"][0]
    out = []
    models = rebin(table,grid)
    fine = {}
    if "finer" in table:
        t = rebin(dict(edges=table["edges"],spectra=table["finer"]),grid)
        fine = dict(zip(table["fine_names"],t.T))
    for k,model in zip(table["names"],models.transpose(1,0,2)):
        projections = axis@model
        row = dict(visit=band,state=k,reference=projections[0],low=min(projections),high=max(projections))
        if k in fine:
            res = remove(v/err[:,None],(fine[k]-model[:,0])/err)
            row.update(extra=fine[k]@axis,refinement=np.linalg.norm(res))
        out.append(row)
    return out,dict(edges=grid,weights=axis,cut=r["limit"][0]*r["ppm_factor"][0],
                    max_error=max(np.asarray(r["sigma"])[:,0])*r["ppm_factor"][0])


def run(actual):
    dest = Path(os.environ["MCEG_RESULT"])
    rows,vectors = [],{}
    for k in BANDS:
        path = ROOT/("reg"+k)
        table = read(path.name+"/predictions.npz")
        rule = json.loads((path/"rules.json").read_text())
        grid = table["reference"]
        err = np.full(grid.shape[1],rule["assumed_ppm"])
        if actual:
            values = [(e,s) for tag,_,(e,_,s) in tables(k) if tag=="primary"]
            if not values:
                continue
            grid,err = values[0]
        r,t = project(k,table,grid,err,rule["pair"])
        rows.extend(r)
        vectors.update({k+"_"+name:v for name,v in t.items()})
        print(k,t["cut"],t["max_error"],flush=True)
    with dest.with_name("axes.csv").open("w") as f:
        w = csv.DictWriter(f,"visit state reference low high extra refinement".split(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    np.savez(dest.with_name("weights.npz"),**vectors)
    mode = "reported" if actual else "design"
    dest.write_text(json.dumps(dict(summary="Fixed predictions in ppm at the "+mode+" sampling. Inspect resolution and model sensitivity.")))


if __name__=="__main__":
    run(len(sys.argv)>1)
