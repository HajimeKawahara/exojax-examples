"""Restore the entire blue and red extensions of the published measurement."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import archived, estimate, summarize, visit
from common import previous
from observations import Observation
from odds_table import compare, read, supported
from passbands import arrays, layout, spec, U


def limits():
    with (U/"uEndOdds/comparisons.csv").open() as f:
        row, = [r for r in csv.DictReader(f) if r["sample"]=="combined"
                and r["view"]=="Edge-sing" and r["relative_to"]=="Edge-paired/SSS"]
    assert row["stable"]=="True"
    return row


def cases():
    v = spec("sing")
    ids = arrays()[0]["bin_index"]
    np.testing.assert_array_equal(ids,np.arange(43,571))
    ii = np.arange(len(v.wave))
    assert len(ii)==576
    for k,take in (("center",(ii>=43)&(ii<571)),("blue",ii<571),("red",ii>=43),
                   ("both",np.ones(len(ii),bool))):
        yield k,Observation(v.data,v.cov,v.wave,mask=take)


def scores(y,nodes=96):
    ix = layout()[0]["Sing"]
    return np.column_stack([visit(y,ix,v,order=nodes)[0] for _,v in cases()])


def profile(mass,p,pi):
    d = {}
    for k,mask in (("all",np.ones(len(p),bool)),("480",p[:,1]==480),("510",p[:,1]==510),
                   ("pair",np.isin(p[:,1],[480,510]))):
        raw = mass[mask]+np.log(pi[mask,None])
        m,cov = estimate(raw,pi[mask])
        est = summarize(m)
        w = np.exp(est.log_weights)
        u = p[mask]
        v = np.c_[u[:,1],u[:,6]>-6.,u[:,1]==480]
        params = (w.T@v).tolist()
        values = np.c_[est.log_z,est.ess,est.peak,np.sqrt(cov.diagonal())].tolist()
        d[k] = dict(integrals=values,supported=list(map(supported,values)),params=params)
    a,b,h = [np.array(d[k]["params"]) for k in ("480","510","pair")]
    prob = np.stack((a[:,1],b[:,1]),axis=1)
    weight = np.column_stack([h[:,2],1.-h[:,2]])
    np.testing.assert_allclose((prob*weight).sum(1),h[:,1],atol=1.e-8)
    dp,dw = prob[-1]-prob[0],weight[-1]-weight[0]
    part = np.array([[dw@prob[0],dp@weight[-1]],[dw@prob[-1],dp@weight[0]]])
    np.testing.assert_allclose(part.sum(1),h[-1,1]-h[0,1],atol=1.e-8)
    d["change"] = part.tolist()
    return d


def report(records,sources):
    out = {}
    for subset in ("all","480","510","pair"):
        by = {"gas":{},"noCH4":{}}
        for model,jobs in sources.items():
            for j in jobs:
                r = records[j][subset]
                if all(r["supported"]):
                    by[model][j] = dict(zip(("center","blue","red","both"),r["integrals"]))
        keep = {k:list(v) for k,v in by.items()}
        out[subset] = dict(keep=keep)
        if not all(keep.values()):
            continue
        tests = [("both","center"),("blue","center"),("both","blue"),("red","center"),("both","red")]
        rows = list(compare(by["gas"],by["noCH4"],tests))
        total,a,b,c,d = [r["pooled"] for r in rows]
        np.testing.assert_allclose([a+b,c+d],total,atol=1.e-8)
        out[subset]["increments"] = rows
    return out


def run(check):
    out = Path(os.environ["MCEG_RESULT"])
    if check:
        y = archived()["y"]
        err = np.max(abs(scores(y)-scores(y,192)),axis=0)
        print("Maximum differences",err,flush=True)
        assert len(y)==71 and err.max()<1.e-6
        info = dict(error=err.tolist(),n=len(y))
    else:
        q = limits()
        sources = dict(gas=q["full"].split(),noCH4=q["omission"].split())
        prev = previous()
        records = {}
        for model,group in sources.items():
            for job in group:
                ref = read(job,"reference")
                assert ref["model"]==model
                with np.load(U/job/"draws.npz") as f:
                    ll = scores(f["y"])
                    i = ref["labels"].index("Edge-sing")
                    m = f["lw"][:,i]+ref["log_z"][i]
                    records[job] = r = profile(m[:,None]+(ll-ll[:,3:]),f["p"],f["pi"][f["take"]])
                for ix,k in ((0,"Edge-paired/SSS"),(3,"Edge-sing")):
                    if job in prev[model]:
                        target = prev[model][job][k]
                    else:
                        i = ref["labels"].index(k)
                        target = [ref[a][i] for a in ("log_z","ess","peak","error")]
                    np.testing.assert_allclose(r["all"]["integrals"][ix],target,atol=1.e-6,rtol=0.)
                print(job,r["all"]["supported"],flush=True)
        paths = report(records,sources)
        if sources==paths["all"]["keep"]:
            for k in ("pooled","low","high"):
                np.testing.assert_allclose(paths["all"]["increments"][0][k],float(q[k]),atol=1.e-6)
        info = dict(paths=paths,records=records)
    out.with_name("ends.json").write_text(json.dumps(info,allow_nan=False,default=lambda x:x.item()))
    out.write_text(json.dumps(dict(summary="Restore the blue and red extensions of the published transmission spectrum in both orders. Check temperature and methane.")))


if __name__=="__main__":
    run(sys.argv[1]=="check")
