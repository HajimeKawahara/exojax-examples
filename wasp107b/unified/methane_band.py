"""Restore complete methane intervals on the same four external visits."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import archived, deleted_blocks, estimate, summarize, visit
from common import previous
from observations import Observation
from odds_table import compare, read
from paired import columns
from passbands import U, layout, spec
from regions import WINDOWS

BANDS = ("core","blue","guard","red")


def data():
    for k,ix,v in columns():
        if k in ("EEE","SSS","SEE","full"):
            yield "Edge-"+{"EEE":"means","full":"sing"}.get(k,"paired/"+k),ix,v
    yield "Edge-native",layout()[0]["G395H"],spec("native")


def run(out,src):
    check = src=="check"
    result = dict(source=src,data={},count={})
    if check:
        a = archived()
    else:
        a = dict(np.load(U/src/"draws.npz"))
        r = read(src,"reference")
        info = read(r["source"],"stats")
        assert info["done"] and info["usable"]
        result.update(model=r["model"],seed=info["seed"])
        pi = a["pi"][a["take"]]
        old = previous()[r["model"]].get(src,{})
    error,anchor = 0.,None
    for key,ix,v in data():
        name = key.removeprefix("Edge-")
        if name=="sing":
            anchor = visit(a["y"],ix,v)[0]
            idx = 2 if check else r["labels"].index(key)
        base = anchor if name=="sing" else visit(a["y"],ix,v)[0]
        if not check or name in ("native","sing","means"):
            if check or key in r["labels"]:
                i = ("native","means","sing").index(name) if check else r["labels"].index(key)
                error = max(error,np.max(abs(base-anchor-a["ll"][:,i]+a["ll"][:,idx])))
        ll = {key:base}
        for k in BANDS:
            lo,hi = WINDOWS[k]
            cut = (v.wave>=lo)&(v.wave<=hi)
            t = Observation(v.data,v.cov,v.wave,v.project,~cut)
            j = ix if v.project is not None else ix[v.mask]
            label = key+"-"+k
            result["count"][label] = int(cut.sum())
            ll[label] = visit(a["y"],j,t)[0]
            if check:
                y = a["y"][0]
                pred, = deleted_blocks(v.data-v.observe(y[ix]),
                    np.zeros((len(cut),0)),v.L,[np.flatnonzero(cut)])
                error = max(error,abs(pred.logpdf-v.logp(y[ix])+t.logp(y[j])),
                    np.max(abs(ll[label]-visit(a["y"],j,t,order=192)[0])))
        if not check:
            m = a["lw"][:,idx]+r["log_z"][idx]-anchor
            w,cov = estimate((m+np.log(pi))[:,None]+np.stack(list(ll.values()),axis=1),pi)
            q = summarize(w)
            for k,val in zip(ll,np.c_[q.log_z,q.ess,q.peak,np.sqrt(cov.diagonal())]):
                result["data"][k] = val.tolist()
            control = old.get(key)
            if control is None:
                i = r["labels"].index(key)
                control = [r[t][i] for t in ("log_z","ess","peak","error")]
            np.testing.assert_allclose(result["data"][key],control,rtol=0.,atol=1.e-6)
        print(key,error,flush=True)
        assert error<1.e-6
    result["error"] = error
    out.with_name("bands.json").write_text(json.dumps(result))


def report(out,jobs):
    groups,seeds = {"gas":{},"noCH4":{}},set()
    for job in jobs:
        row = read(job,"bands")
        assert row["seed"] not in seeds and row["count"]==read(jobs[0],"bands")["count"]
        seeds.add(row["seed"])
        groups[row["model"]][row["source"]] = row["data"]
    pairs = [(key,key+"-"+k) for key,_,_ in data() for k in BANDS]
    rows = list(compare(groups["gas"],groups["noCH4"],pairs))
    with out.with_name("bands.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    if sys.argv[1]=="table":
        report(dest,sys.argv[2:])
    else:
        run(dest,sys.argv[1])
    dest.write_text(json.dumps(dict(summary="Internal Edge comparison restoring complete wavelength intervals. Check both endpoint weights and replication.")))
