"""Switch or withhold partial bins while keeping the G395H operators fixed."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import archived, estimate, selected, summarize, visit
from common import previous
from depth_changes import changes, columns, Observation, read, table, U
from passbands import arrays
from solve import activity


def response(views,y,q,store=None):
    w = views["EEE"][1].wave
    side = (w>=3.20)&(w<=3.44)&~q
    joint = side|q
    cov = views["EEE"][1].cov
    o = Observation(w,cov,w,mask=side)
    x = np.column_stack([np.ones(len(w)),w])
    color = activity(3400)[1]
    def detrend(d):
        b = np.linalg.lstsq(o.white(x[side]),o.white(d[side[joint]]),rcond=None)[0]
        return d[q[joint]]-x[q]@b
    raw = (views["SSS"][1].data-views["EEE"][1].data)[joint]
    np.testing.assert_allclose(detrend(raw),read("uLocalCase","changes")["ppm"]["local"],atol=1.e-8)
    result = {}
    for f in (-.05,0.,.05):
        pred = []
        for ix,v in views.values():
            a = (1.-min(f,0.)*color[ix])/(1.+max(f,0.)*color[ix])
            z = (y[:,ix]*a).T
            pred.append(z[joint] if v.project is None else v.project[joint]@z)
        delta = pred[1]-pred[0]
        if store is not None:
            store[f] = detrend(delta)
        result[f] = {k:np.stack([z.min(1),z.max(1)]).tolist()
                     for k,z in (("raw",delta[q[joint]]),("local",detrend(delta)))}
    return result


def switch(views,tag,take,y):
    from scipy.sparse import hstack, diags

    (i,e),(j,s) = views.values()
    if tag=="E":
        return i,e.project
    if tag=="S":
        return j,s.project
    flag = take if tag=="part1" else ~take
    p = hstack([e.project.multiply((~flag)[:,None]),diags(flag.astype(float))],format="csr")
    ix = np.r_[i,j]
    np.testing.assert_allclose(p@y[ix],np.where(flag,y[j],e.observe(y[i])),atol=1.e-8)
    return ix,p


def run(out,*jobs):
    views = {k:(ix,v) for k,ix,v in columns() if k in ("EEE","SSS")}
    e,s = [v for _,v in views.values()]
    local = dict(changes(e,s,True))["local"]
    q = (e.wave>=3.28)&(e.wave<=3.36)
    peak = abs(e.wave-3.31866)<.00001
    assert peak.sum()==1 and peak[np.argmax(abs(local))]
    keep = arrays()[0]["coverage"]>=.99
    assert keep[q].sum()==19 and not keep[peak][0]
    info = dict(count={"part":1},smooth=local[q].tolist(),sources={},error=0.)
    all_rows = np.ones(len(q),bool)
    cases = [("peak",peak,all_rows),("others",q&~peak,all_rows),("covered",q&keep,all_rows),
             ("dropPeak",q&~peak,~peak),("dropPartial",q&keep,keep|~q)]
    joint = jobs[0]=="joint"
    if joint:
        jobs = jobs[1:]
        cases.append(("whole",q,all_rows))
    for src in jobs:
        check = src=="check"
        if check:
            a = archived()
        else:
            ref = read(src,"reference")
            state = read(ref["source"],"stats")
            assert state["done"] and state["usable"]
            info["sources"][src] = row = dict(seed=state["seed"],model=ref["model"],data={})
            a = dict(np.load(U/src/"draws.npz"))
            i = ref["labels"].index("Edge-means")
            pi = a["pi"][a["take"]]
            def camera(law):
                obs = selected(law)
                return visit(a["y"],obs.ix["F322W2"],obs.obs["F322W2"])[0]
            dc = camera("Three")-camera("Edge")
            old = previous()[ref["model"]].get(src,{})
        info.setdefault("response",{})[src] = response(views,a["y"],q)
        for key,(ix,v) in views.items():
            saved = {}
            for name,take,use in cases:
                delta = local*take
                ll = {}
                for tag,y in [("E",e.data),("S",s.data),("part1",e.data+delta),("part2",s.data-delta)]:
                    cache = (tag,use.sum()) if len(tag)==1 else (tag,name)
                    if cache not in saved:
                        j,p = switch(views,tag,take,a["y"][0]) if joint else (ix,v.project)
                        t = Observation(y,v.cov,v.wave,p,use)
                        z = visit(a["y"],j,t)[0]
                        if check:
                            err = np.max(abs(z-visit(a["y"],j,t,order=192)[0]))
                            info["error"] = max(err,info["error"])
                            assert err<1.e-6
                        saved[cache] = z
                    ll[tag] = saved[cache]
                if check:
                    continue
                if key=="EEE" and name=="peak":
                    base = a["lw"][:,i]+ref["log_z"][i]+np.log(pi)-ll["E"]
                for law,shift in [("Edge",0.),("Three",dc)]:
                    z,c = estimate((base+shift)[:,None]+np.stack(list(ll.values()),axis=1),pi)
                    p = summarize(z)
                    vals = np.c_[p.log_z,p.ess,p.peak,np.sqrt(c.diagonal())]
                    row["data"][law+key[1:]+"_"+name] = dict(zip(ll,vals.tolist()))
                    if law=="Edge" and name=="peak":
                        for tag,val in zip(("E","S"),vals):
                            code = tag+key[1]+(tag if joint else key[2])
                            lab = "Edge-"+("means" if code=="EEE" else "paired/"+code)
                            target = old.get(lab)
                            if target is None:
                                target = [ref[k][ref["labels"].index(lab)] for k in ("log_z","ess","peak","error")]
                            np.testing.assert_allclose(val,target,atol=1.e-6,rtol=0.)
            print(src,key,len(saved),info["error"],flush=True)
    out.with_name("changes.json").write_text(json.dumps(info))


def errors(out,*jobs):
    from scipy.stats import norm

    e,s = [v for k,ix,v in columns() if k in ("EEE","SSS")]
    w = e.wave
    q = (w>=3.28)&(w<=3.36)
    side = (w>=3.20)&(w<=3.44)&~q
    x = np.column_stack([np.ones(len(w)),w])
    obs = Observation(w,e.cov,w,mask=side)
    h = np.eye(len(w))[q]
    h[:,side] = -x[q]@np.linalg.lstsq(obs.white(x[side]),obs.white(np.eye(side.sum())),rcond=None)[0]
    np.testing.assert_allclose(h@x,0.,atol=1.e-10)
    d = h@(s.data-e.data)
    np.testing.assert_allclose(d,read("uLocalCase","changes")["ppm"]["local"],atol=1.e-8)
    u,v = [np.linalg.norm(h@a.L,axis=1) for a in (e,s)]
    cases = {}
    for job in jobs:
        t = read(job,"changes")["response"]
        assert not t.keys() & cases.keys()
        cases.update(t)
    a = np.stack([r["local"] for row in cases.values() for r in row.values()])
    low,high = a[:,0].min(0),a[:,1].max(0)
    gap = d-np.clip(d,low,high)
    # The same correlation sensitivity as in gpu/partition.py.
    rho = lambda z:(u*u+v*v-(gap/z)**2)/(2.*u*v)
    z = norm.isf(.025/q.sum())
    rows = dict(w=w[q],difference=d,minimum=low,maximum=high,gap=gap,
        sigma_E=u,sigma_S=v,smallest_sd=abs(u-v),largest_sd=u+v,
        for_two_sd=rho(2.),for_family=rho(z))
    result = dict(sources=list(cases),critical=z,rows={k:t.tolist() for k,t in rows.items()})
    out.with_name("errors.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    if sys.argv[1]=="errors":
        errors(out,*sys.argv[2:])
    elif sys.argv[1]=="table":
        table(out,*sys.argv[2:])
    else:
        run(out,*sys.argv[1:])
    note = ("Unknown cross-covariance in the 23 Q differences. Use the same adjacent baseline."
            if sys.argv[1]=="errors" else
            "Switch partial Q depths. Check the registered response choice and sampling failures.")
    out.write_text(json.dumps(dict(summary=note)))
