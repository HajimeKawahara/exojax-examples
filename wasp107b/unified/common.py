"""Check focused Edge integrations on the alternative G395H measurements."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from marginal import COMMON, likelihood, selected
from odds_table import compare, read
from passbands import U, VISITS, arrays, layout, spec


def measurements():
    from observations import total
    from paired import columns
    from phase import observations

    g,y,_,_ = arrays()
    ix = layout()[0]["G395H"]
    result = {"Edge-native":(spec("native"),ix)}
    for k,i,v in columns():
        name = {"full":"sing","EEE":"means"}.get(k,"paired/"+k)
        result["Edge-"+name] = v,i
    for k,v in observations(g,total(g,"correlated")):
        if k in ("shift3","shift4","shift5"):
            v.data = v.observe(y)
            result["Edge-"+k] = v,ix
    assert set(result)==set(COMMON)
    return [result[k] for k in COMMON]


def previous(omit="noCH4",table="uTableMethane"):
    models = {"gas":{}, omit:{}}
    with (U/table/"integrals.csv").open() as f:
        for r in csv.DictReader(f):
            if r["model"] in models and r["view"] in COMMON:
                d = models[r["model"]].setdefault(r["source"],{})
                d[r["view"]] = np.array([float(r[k]) for k in ("log_z","ess","peak","sd")])
    assert all(d.keys()==set(COMMON) for group in models.values() for d in group.values())
    return models


def check(dest):
    from band_forecast import visit
    from native import archived

    original = archived()
    y = original["y"]
    edge = selected("Edge")
    extra = sum(visit(y,edge.ix[k],edge.obs[k],order=192)[0] for k in VISITS[1:])
    target = np.stack([visit(y,i,v,order=192)[0]+extra for v,i in measurements()],axis=1)
    ids = [COMMON.index("Edge-"+k) for k in ("native","means","sing")]
    errors = {"original":np.max(abs(target[:,ids]-original["ll"][:,:3]))}
    for svd in (True,False):
        terms = likelihood(96,svd=svd,common=True)
        errors["guide" if svd else "reference"] = np.max(abs(target-np.stack([terms(s) for s in y])))
    print(len(y),errors,flush=True)
    assert max(errors.values())<1.e-6
    ref = {m:[round(float(np.median([a[k][0] for a in t.values()])),1) for k in COMMON]
           for m,t in previous().items()}
    dest.with_name("quadrature.json").write_text(json.dumps(dict(
        labels=COMMON,errors=errors,references=ref)))
    return "Checked the focused likelihoods on archived spectra. Shifts use all earlier estimates."


def contrasts():
    pair = lambda s: "Edge-means" if s=="EEE" else "Edge-paired/"+s
    for k in COMMON:
        yield k,""
        if k!="Edge-means":
            yield k,"Edge-means"
        if "shift" in k:
            yield "Edge-native",k
        if "paired/" in k:
            word = k.split("/")[1]
            for j,x in enumerate(word):
                if x=="S" and word.count("S")>1:
                    yield k,pair(word[:j]+"E"+word[j+1:])
    yield "Edge-sing",pair("SSS")


def report(dest,sources,omit="noCH4",table="uTableMethane"):
    models = {"gas":{}, omit:{}}
    seeds = set()
    for s in sources:
        r = read(s,"reference")
        a = read(r["source"],"stats")
        assert a["done"] and a["labels"]==r["labels"]==COMMON
        assert a["seed"] not in seeds
        seeds.add(a["seed"])
        models[r["model"]][s] = dict(zip(COMMON,np.stack(
            [r[k] for k in ("log_z","ess","peak","error")],axis=1)))
    assert len(models["gas"]) in (2,4) and len(models[omit])==2
    old = previous(omit,table)
    rows = []
    for group,table in (("original",old),("focused",models),
                        ("combined",{m:old[m]|models[m] for m in old})):
        tests = compare(table["gas"],table[omit],contrasts())
        rows.extend(dict(sample=group,**t) for t in tests)
    with dest.with_name("comparisons.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return "Edge gas comparisons on alternative samplings. Retain all supported seeds in the combined test."


def offsets(dest,sources):
    from node_check import audit
    from full_path import run as paths

    # Reproduce the methane calculation using the larger table.
    report(dest,sources,table="uTableAll")
    assert dest.with_name("comparisons.csv").read_bytes()==(U/"uEndOdds/comparisons.csv").read_bytes()
    paths(*sources,table="uTableAll")
    assert read(dest.parent.name,"path")==read("uFullPath","path")
    obs = measurements()
    result,errors = {},{}
    for omit in ("noCO","noCS2"):
        records = previous(omit,"uTableAll")[omit]
        assert len(records)==2
        result[omit] = [round(float(np.median([d[k][0] for d in records.values()])),1)
                        -(2.5 if k in ("Edge-sing","Edge-paired/SSS")
                          else float(k.startswith("Edge-paired/S"))) for k in COMMON]
        for job in records:
            ref = read(job,"reference")
            assert ref["model"]==omit
            errors[job] = audit(job,obs,pilot=True)
    data = dict(labels=COMMON,references=result,errors=errors)
    dest.with_name("quadrature.json").write_text(json.dumps(data))
    return "Reproduced the methane comparisons and checked main likelihoods on both omission pairs. Fixed common-center proposal shifts."


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    if len(sys.argv)>1 and sys.argv[1]=="offsets":
        note = offsets(dest,sys.argv[2:])
    elif len(sys.argv)>1 and sys.argv[1].startswith("no"):
        note = report(dest,sys.argv[2:],sys.argv[1],"uTableAll")
    else:
        note = check(dest) if len(sys.argv)==1 else report(dest,sys.argv[1:])
    dest.write_text(json.dumps(dict(summary=note)))
