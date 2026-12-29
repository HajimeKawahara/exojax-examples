"""Repeat the camera comparisons with the F322W2 step held at zero."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import estimate, selected, summarize, visit
from errors import law
from observations import Observation
from odds_table import U, compare, read, summary
from passbands import Sample


RULES = {"Edge":"0.5/0","Mix":"1/0","Three":"0/1","EqualHalf":"0.5/0.5"}
BAND = "F322W2"
IDS = [0,1,2,9]


def collect(src,scan=False):
    ref = read(src,"reference")
    focused = scan or src.startswith("uCommon")
    old = (dict(source=src,views=["native","means","sing"],data=dict.fromkeys(("primary","Pegasus","tshirt")))
           if focused else read(src[:-3]+"CameraScales","calibration"))
    ids = [ref["labels"].index("Edge-"+key)for key in old["views"]]
    assert focused or ids==IDS
    stats = read(ref["source"],"stats")
    assert stats["done"] and stats["usable"] and old["source"]==src
    with np.load(U/src/"draws.npz") as a:
        y,pi = a["y"],a["pi"][a["take"]]
        mass = (a["lw"]+ref["log_z"])[:,ids]
    edge = selected("Edge")
    base = mass-visit(y,edge.ix[BAND],edge.obs[BAND])[0][:,None]
    data = {}
    error = 0.
    for name,tab in old["data"].items():
        if scan and name!="primary":
            continue
        variant = "" if name=="primary" else name
        obs = Sample(subset=[BAND],level="poly",camera=variant)
        v,ix = obs.obs[BAND],obs.ix[BAND]
        step = obs.design[BAND][:,2]
        np.testing.assert_array_equal(step,v.wave>=2.893)
        for rule,label in RULES.items():
            if scan and rule!="Edge":
                continue
            full = law(BAND,v.wave,np.sqrt(v.cov.diagonal()),rule)
            widths = range(0,301,25) if scan else (300,0)
            for width in widths:
                tag = {0:"linear",300:"step"}.get(width,str(width))
                c = full+(width**2-300.**2)*np.outer(step,step)
                target = Observation(v.data,c,v.wave)
                def masses(order):
                    score = visit(y,ix,target,order=order)[0]-.5*target.logdet
                    return base+score[:,None]
                m = masses(96)
                z = summarize(m)
                error = max(error,float(abs(z.log_z-summarize(masses(192)).log_z).max()))
                assert error<1.e-6,error
                _,cov = estimate(m+np.log(pi[:,None]),pi)
                columns = np.array([z.log_z,z.ess,z.peak,np.sqrt(cov.diagonal())])
                if focused and tag=="step" and rule=="Edge" and name=="primary":
                    check = np.array([ref[k]for k in ("log_z","ess","peak","error")])[:,ids]
                    check[0] -= .5*target.logdet
                    np.testing.assert_allclose(columns,check,atol=1.e-7,rtol=1.e-8)
                if not focused and tag=="step":
                    r = tab["records"][label]
                    np.testing.assert_allclose(columns,[r[k][1]for k in ("log_z","ess","peak","sd")],
                                               atol=1.e-7,rtol=1.e-8)
                for key,values in zip(old["views"],columns.T,strict=True):
                    data["/".join([name,rule,tag,key])] = values.tolist()
    print(src,len(data),error,flush=True)
    return stats["seed"],ref["model"],data,error


def run(*sources):
    out = Path(os.environ["MCEG_RESULT"])
    groups,errors,seeds = {},{},set()
    scan = sources[0]=="scan"
    if scan:
        sources = sources[1:]
        initial = read("uStepExtraCH4","step")["integrals"]
    combine = sources[0]=="combine"
    if combine:
        _,model,control,*sources = sources
        initial = read("uStepRun","step")
        for name in ("gas",model):
            groups[name] = {src:{k:v for k,v in items.items() if not k.endswith("/full")}
                            for src,items in initial["integrals"][name].items()}
            for src in groups[name]:
                seeds.add(read(read(src,"reference")["source"],"stats")["seed"])
    for src in sources:
        seed,model,data,errors[src] = collect(src,scan)
        if scan:
            for k,v in data.items():
                if k in initial[model][src]:
                    np.testing.assert_allclose(v,initial[model][src][k],atol=1.e-7,rtol=1.e-10)
        assert seed not in seeds
        seeds.add(seed)
        groups.setdefault(model,{})[src] = data
    assert all(row.keys()==data.keys()for group in groups.values()for row in group.values())
    views,steps = [],[]
    for key in data:
        views.append((key,""))
        if key.endswith("/native"):
            views.append((key,key.removesuffix("native")+"means"))
        if scan and key.endswith("/sing"):
            views.extend((key,key.removesuffix("sing")+v)for v in ("native","means"))
        if "/step/" in key:
            steps.append((key,key.replace("/step/","/linear/")))
    changes = {}
    for name,group in groups.items():
        changes[name] = {}
        for key,base in steps:
            idx,delta,z = summary(group,key,base)
            stable = len(idx)>=2 and np.ptp(delta[idx])<.5
            changes[name][key] = dict(eligible=idx,variation=delta[idx].tolist(),
                                      log_factor=z if stable else None)
    if scan:
        assert all(groups[k].keys()==initial[k].keys()for k in initial)
        assert len(data)==39 and len(steps)==3
    gas = groups["gas"]
    ratios = {name:list(compare(gas,other,views+steps)) for name,other in groups.items() if name!="gas"}
    if combine:
        name, = ratios
        with (U/control/"comparisons.csv").open() as f:
            table = {(r["view"],r["relative_to"]):r for r in csv.DictReader(f) if r["sample"]=="combined"}
        matched = 0
        for r in ratios[name]:
            key,base = r["view"],r["relative_to"]
            if key.startswith("primary/Edge/step/") and base in ("","primary/Edge/step/means"):
                ref = table["Edge-"+key.split("/")[-1],"Edge-means" if base else ""]
                assert all(str(r[k])==ref[k]for k in ("full","omission","stable"))
                for k in ("pair_range","low","high","pooled"):
                    np.testing.assert_allclose(r[k],float(ref[k]),atol=1.e-7,rtol=0.)
                matched += 1
        assert matched==4
    report = dict(integrals=groups,errors=errors,steps=changes,comparisons=ratios)
    out.with_name("step.json").write_text(json.dumps(report,default=lambda x:x.item(),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Effect of a single F322W2 calibration direction. Compare stable entries only within an extraction.")))


if __name__=="__main__":
    run(*sys.argv[1:])
