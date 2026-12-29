"""Localize a change of extracted depths using the existing common-center integrals."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize

from band_forecast import archived, estimate, selected, summarize, visit
from common import previous
from observations import Observation
from odds_table import compare, read, supported
from paired import columns
from passbands import U
from regions import WINDOWS


def changes(e,s,local):
    w,d = e.wave,e.d
    np.testing.assert_array_equal(s.wave,w)
    delta = s.data-e.data
    x = np.column_stack([np.ones(len(w)),w,d,w*d])
    keep = (w<3.05)|(w>3.55)
    o = Observation(delta,e.cov,w,mask=keep)
    op = factorize(x[keep],cholesky=o.L)
    beta = np.linalg.lstsq(o.white(x[keep]),o.white(o.data),rcond=None)[0]
    line = x@beta
    r = delta-line
    np.testing.assert_allclose(np.linalg.norm(o.white(r[keep])),
                               np.linalg.norm(op.apply(o.data)),atol=1.e-8,rtol=0.)
    yield "smooth",line
    if local:
        q = (w>=3.28)&(w<=3.36)
        side = (w>=3.20)&(w<=3.44)&~q
        def trend(cov,mask,values):
            v = Observation(values,cov,w,mask=mask)
            a = np.linalg.lstsq(v.white(x[mask,:2]),v.white(v.data),rcond=None)[0]
            return x[:,:2]@a
        narrow = (delta-trend(e.cov,side,delta))*q
        broad = trend(e.cov,q,narrow)*q
        yield "detector",(delta-trend(e.cov,~d&~q,delta))*q
        yield "local",narrow
        yield "sing",(delta-trend(s.cov,side,delta))*q
        yield "level_slope",broad
        yield "internal",narrow-broad
        return
    for name in ("core","blue","guard","red","CO","methane"):
        lo,hi = WINDOWS[name] if name!="methane" else (3.05,3.55)
        take = (w>=lo)&(w<=hi)
        if name=="core":
            assert take.sum()==23
        if name in ("core","methane"):
            yield "raw_"+name,delta*take
        yield name,r*take


def run(out,*jobs):
    views = {k:(ix,v) for k,ix,v in columns() if k in ("EEE","SSS")}
    e,s = [v for _,v in views.values()]
    depths = dict(E=e.data,S=s.data)
    local = jobs[0]=="local"
    if local:
        jobs = jobs[1:]
    pieces = dict(changes(e,s,local))
    for name,diff in pieces.items():
        depths[name+"1"] = e.data+diff
        depths[name+"2"] = s.data-diff
    info = dict(count={k:int(np.count_nonzero(v)) for k,v in pieces.items()},
                smooth=pieces["smooth"].tolist(),sources={},error=0.)
    if local:
        q = (e.wave>=3.28)&(e.wave<=3.36)
        info["ppm"] = {k:v[q].tolist() for k,v in pieces.items()}
    for src in jobs:
        check = src=="check"
        if check:
            a = archived()
        else:
            r = read(src,"reference")
            state = read(r["source"],"stats")
            assert state["done"] and state["usable"]
            info["sources"][src] = record = dict(seed=state["seed"],model=r["model"],data={})
            ref = previous()[r["model"]].get(src,{})
            a = dict(np.load(U/src/"draws.npz"))
            i = r["labels"].index("Edge-means")
            pi = a["pi"][a["take"]]
            def camera(law):
                obj = selected(law)
                return visit(a["y"],obj.ix["F322W2"],obj.obs["F322W2"])[0]
            dc = camera("Three")-camera("Edge")
        for key,(ix,v) in views.items():
            ll = {}
            for tag,y in depths.items():
                obs = Observation(y,v.cov,v.wave,v.project)
                ll[tag] = visit(a["y"],ix,obs)[0]
                if check:
                    error = np.max(abs(ll[tag]-visit(a["y"],ix,obs,order=192)[0]))
                    info["error"] = max(info["error"],error)
                    assert error<1.e-6
            if key=="EEE":
                baseline = ll["E"]
            print(src,key,len(ll),info["error"],flush=True)
            if check:
                continue
            m = a["lw"][:,i]+r["log_z"][i]-baseline+np.log(pi)
            for law,shift in [("Edge",0.),("Three",dc)]:
                z,c = estimate((m+shift)[:,None]+np.stack(list(ll.values()),axis=1),pi)
                q = summarize(z)
                data = np.c_[q.log_z,q.ess,q.peak,np.sqrt(c.diagonal())]
                record["data"][law+key[1:]] = dict(zip(ll,data.tolist()))
                if law=="Three":
                    continue
                for tag,val in zip(("E","S"),data):
                    label = "Edge-"+("means" if tag+key[1:]=="EEE" else "paired/"+tag+key[1:])
                    if label in ref:
                        old = ref[label]
                    else:
                        j = r["labels"].index(label)
                        old = [r[k][j] for k in ("log_z","ess","peak","error")]
                        np.testing.assert_allclose(ll[tag]-baseline,a["ll"][:,j]-a["ll"][:,i],
                                                   atol=1.e-6,rtol=0.)
                    np.testing.assert_allclose(val,old,atol=1.e-6,rtol=0.)
    out.with_name("changes.json").write_text(json.dumps(info))


def table(out,*jobs):
    results,seeds,records = [],set(),{}
    first = read(jobs[0],"changes")
    for job in jobs:
        data = read(job,"changes")
        assert data["count"]==first["count"] and data["smooth"]==first["smooth"]
        for name,record in data["sources"].items():
            assert record["seed"] not in seeds and name not in records
            records[name] = record
            seeds.add(record["seed"])
    for label in next(iter(records.values()))["data"]:
        for k in first["count"]:
            a,b = k+"1",k+"2"
            tests = [("S","E"),(a,"E"),("S",b),(b,"E"),("S",a)]
            groups = {"gas":{},"noCH4":{}}
            for name,r in records.items():
                d = r["data"][label]
                if all(supported(d[j]) for j in ("E","S",a,b)):
                    groups[r["model"]][name] = d
            if all(groups.values()):
                path = list(compare(*groups.values(),tests))
            else:
                path = [dict(view=y,relative_to=x,full=" ".join(groups["gas"]),
                        omission=" ".join(groups["noCH4"]),pair_range=None,low=None,
                        high=None,pooled=None,first_two=None,stable=False) for y,x in tests]
            if path[0]["pooled"] is not None:
                t,f,l,h,j = [row["pooled"] for row in path]
                np.testing.assert_allclose([f+j,h+l],t,atol=1.e-7,rtol=0.)
            for row in path:
                results.append(dict(law=label,component=k,**row))
    with out.with_name("paths.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    if sys.argv[1]=="table":
        table(out,*sys.argv[2:])
    else:
        run(out,*sys.argv[1:])
    out.write_text(json.dumps(dict(summary="Switch parts of the extracted depths on the same 528 centers. Use only paths with joint support.")))
