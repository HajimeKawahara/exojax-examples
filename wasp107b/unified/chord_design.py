"""Pressure tests allowing for stellar lines in the blocked flux."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from chord import counts, planets, read, support, Sulfur, TEMPS, U, VARIANTS
from repeat import view
from robust import design


def bank(out):
    engine = Sulfur()
    nu = np.asarray(engine.arts[0].nu_grid)
    labels,_,_,columns = zip(*planets(engine,[0.]))
    y = np.column_stack([np.ones(len(nu)),*columns])
    assert list(labels)==read("uChord","effects")["cases"]
    result = {}
    for name in VARIANTS+["fine"]:
        args = ("base",10,21) if name=="fine" else (name,5,9)
        a,b = counts(nu,y,*args)
        result[name] = np.array([a,b])
        np.testing.assert_allclose(a[:,:,TEMPS.index(4400)],b[:,:,TEMPS.index(4400)],rtol=0.,atol=1.e-6)
        assert np.min(result[name])>0.
        print(name,a.shape,flush=True)
    np.savez(out.with_name("light.npz"),**result)
    out.with_name("cases.json").write_text(json.dumps(dict(labels=labels,star=TEMPS)))
    return "Integrated counts for twelve atmospheres, two grids and nine responses with a denser quadrature control."


def worst(h,variants,split,labels):
    bounds = []
    for i,sign in enumerate((-1.,1.)):
        rows = []
        for name,(q,d,b) in variants.items():
            z = 1.+.05*(d-1.)
            for j in range(split*i,split*(i+1)):
                s = support(sign*h*q[:,j],z,1.+.05*(b[:,j]/q[:,j,None]-1.))
                rows.append((s,name,j))
        s,name,j = max(rows,key=lambda x:x[0].value)
        bounds.append(dict(limit=sign*max(row[0].upper for row in rows),
                     witness=sign*s.value,model=labels[j],response=name,
                     disk=s.disk.tolist(),chord=TEMPS[s.chord]))
    return bounds


def fit(out,side,steps):
    job = "uCO"+side
    sets = read(job+"Time","choices")
    labels = [k.split("/")[1] for k in sets["A"]+sets["B"]]
    cases = read("uChordBank","cases")
    assert cases["star"]==TEMPS
    ids = [cases["labels"].index(k) for k in labels]
    split = len(sets["A"])
    assert len(labels)==2*split==6
    old = dict(np.load(U/(job+"Mask")/"forecasts.npz"))
    refs = read(job+"Response","plans")
    colors = dict(np.load(U/"uWeakShift/forecasts.npz"))
    light = dict(np.load(U/"uChordBank/light.npz"))
    rng = np.random.default_rng(1576149)
    weights,records = {},{}
    for tag in ("native","means"):
        _,v,_ = view(tag,"Mix-full")
        sub = v.mask if tag=="native" else slice(None)
        def back(h):
            return h if tag=="native" else v.project.T@h
        def row(k,index):
            f = light[k][index,sub]
            b = f[:,np.array(ids)+1,:]
            q = b[:,:,TEMPS.index(4400)]
            if k!="fine":
                np.testing.assert_allclose(q,old[k][sub],atol=1.e-5,rtol=0.)
            return q,f[:,0],b
        channel = [(old[k][sub],colors[k][sub]) for k in VARIANTS]
        high = {k:row(k,1) for k in VARIANTS}
        both = channel+[row(k,0) for k in VARIANTS]+list(high.values())
        control = dict(fine=row("fine",1))
        r = refs[tag]
        with np.load(U/(job+"Response")/"weights.npz") as data:
            z = back(data[tag])
        def check(group,ref):
            a,b = worst(z,group,split,labels)
            np.testing.assert_allclose([a["limit"],b["limit"]],ref,atol=1.e-6,rtol=0.)
            sd = max(r["sd"].values())/np.sqrt(r["worst"]["n"])
            return dict(A=a,B=b,size=[norm.sf((r["cut_A"]-b["witness"])/sd),
                                     norm.cdf((r["cut_B"]-a["witness"])/sd)])
        t = read("uChord","effects")["results"][side+tag]["resolved"]
        tests = dict(old=check(high,[t["low"],t["high"]]),
                     fine=check(control,read("uChordFine","effects")["bounds"][side+tag]["resolved"]["base"]))
        for name,variants in (("original",channel),("resolved",list(high.values())),("union",both)):
            x,h = design(tag,"Mix-full",None,split,32 if name=="original" else int(steps),rng,variants)
            assert h is not None
            if name=="original":
                np.testing.assert_allclose([x["lower"],x["upper"]],[r["lower"],r["upper"]],atol=1.e-6,rtol=0.)
            a,b = worst(back(h),control,split,labels)
            x.update(data=h@v.data,fine=[a["limit"],b["limit"]])
            tests[name] = x
            weights[tag+"_"+name] = h
            print(tag,name,x["lower"],x["upper"],x["worst"]["n"],flush=True)
            records[tag] = tests
            out.with_name("plans.json").write_text(json.dumps(records,allow_nan=False))
    np.savez(out.with_name("weights.npz"),**weights)
    return "Check feasible false alarms on the old weights. Seek common CO contrasts over the three stellar treatments."


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    summary = bank(out) if sys.argv[1]=="bank" else fit(out,*sys.argv[1:])
    out.write_text(json.dumps(dict(summary=summary)))
