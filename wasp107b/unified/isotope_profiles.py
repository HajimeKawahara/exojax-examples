"""Challenge the CO profile rules after refitting both carbon isotope ratios."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from co_cases import SHAPE
from co_risk import MODELS, U, calibrate, read, wins
from level_transfer import load
from passbands import layout
from repeat import view


def forecast(plan,tag,y):
    p = read(plan,"plans")
    assert p["count"]==[5,14,10]
    with np.load(U/plan/"weights.npz") as f:
        w = np.vstack([f[k] for k in p["pairs"]])
    _,v,x = view(tag,"Mix-full")
    cov = w@v.cov@w.T
    np.testing.assert_allclose(w@x,0.,atol=1.e-7)
    np.testing.assert_allclose(np.diag(cov),1.,atol=1.e-7)
    a,b = np.array([(s["min_A"],s["max_B"]) for s in p["pairs"].values()]).T
    n = p["visits"]
    rule = calibrate(3,a,b,n**-.5)
    np.testing.assert_allclose(rule.first,p["limits"]["first"])
    return wins((w@v.observe(y)).T,cov,rule,n)


def run(src,native,means):
    out = Path(os.environ["MCEG_RESULT"])
    joint = read("uJointFull","scores")
    states = read(src,"scores")
    bounds = read(src+"Windows","windows")
    checks = read(src+"Lines","tests")["tests"]
    y,_,keys,_ = load(src)
    tests = {k:forecast(job,k,y[layout()[0]["G395H"]])
             for k,job in (("native",native),("means",means))}
    rows = []
    for i,name in enumerate(keys):
        profile,label = name.removeprefix("noiseThree-full").rsplit("_",1)[0].split("|")
        shape = profile.split("~")[0]
        side = "weak" if shape.startswith("CS2-") else next(k for k,v in SHAPE.items() if v==shape)
        coords = MODELS.index(side)
        s = states[name]
        ctrl = joint[name.replace("|"+label,"")]
        rise = s["cost"]-ctrl["cost"]
        if label=="both@1":
            assert abs(rise)<.01
        assert abs(s["p"][6]-np.log10(3.e-8))<1.e-9 and s["p"][1]==510
        key = src+"/"+name
        line = checks[key]
        row = dict(profile=profile,co=side,test=label,q=s["cost"],rise=rise,
            spread=s["spread"],joint=line["joint"],peak=line["maximum"])
        j = bounds["names"].index(key)
        np.testing.assert_allclose(line["q"],bounds["joint"][j],atol=1.e-7)
        for k in ("means","extra"):
            row[k] = bounds[k][j]
        for gas,interval in (("co2","4.15-4.5"),("carbon","4.5-5.0"),("co_lines","4.52-4.82")):
            for order,c in bounds["windows"][interval].items():
                row[gas+"_"+order] = c["q"][j]
        for tag,p in tests.items():
            row[tag+"_power"] = p[i,coords]
            row[tag+"_error"] = np.delete(p[i],coords).sum()
        rows.append(row)
    with out.with_name("comparison.csv").open("w",newline="") as f:
        doc = csv.DictWriter(f,list(rows[0]))
        doc.writeheader()
        doc.writerows(rows)
    out.write_text(json.dumps(dict(summary="Profile, band and native forecast tests after changing the isotope ratios at 510 K. Forecasts use a quiet star and the nominal response.")))


def extend(src,reference,native,means,base,widths):
    from co_cases import cases
    from co_family import evaluate
    from width_co import spectra

    out = Path(os.environ["MCEG_RESULT"])
    bank,weights = {},{}
    grouped = [dict() for _ in MODELS]
    for k,r,(p,_) in cases(base.split(",")):
        if r["admit"]:
            grouped[MODELS.index(r["profile"])][k] = p
    assert list(map(len,grouped))==[5,14,10]
    with (U/reference/"comparison.csv").open() as stream:
        info = {(d["profile"],d["test"]):d for d in csv.DictReader(stream)}
    y,_,keys,_ = load(src)
    def rows(tags):
        for name,p in zip(keys,y.T,strict=True):
            d = info[tuple(name.removeprefix("noiseThree-full").rsplit("_",1)[0].split("|"))]
            if d["test"] in tags:
                yield "ratio",MODELS.index(d["co"]),src+"/"+name,p
    waves = layout()[0]["G395H"]
    for label,more,n in (("admit",[],29),("nominal",rows(["both@1"]),35),
            ("common",rows(["both@0.5","both@2"]),47),("widths",spectra(widths.split(",")),116),
            ("stress",rows(["CO@16"]),122)):
        for _,i,key,p in more:
            grouped[i][key] = p
        assert sum(map(len,grouped))==n
        names = [k for g in grouped for k in g]
        truth = np.repeat(np.arange(3),list(map(len,grouped)))
        signal = np.stack([p[waves] for g in grouped for p in g.values()],axis=1)
        for tag,rule in (("native",native),("means",means)):
            q = forecast(rule,tag,signal)
            correct = q[np.arange(n),truth]
            wrong = q.sum(1)-correct
            old = read("uCOFamily","plans")[tag+"/admit"]
            a,w = evaluate(tag,"",0.,[],grouped)
            if label=="admit":
                assert a["visits"]==old["visits"]
                for side in MODELS:
                    for k in ("size","power"):
                        np.testing.assert_allclose(a["inside"][side][k],old["inside"][side][k],atol=1.e-7)
            if label=="stress":
                for j,name in enumerate(names):
                    if name.startswith(src+"/"):
                        d = info[tuple(name.split("-full")[1].rsplit("_",1)[0].split("|"))]
                        np.testing.assert_allclose([correct[j],wrong[j]],
                            [float(d[tag+"_power"]),float(d[tag+"_error"])],atol=1.e-7)
                a["frozen"] = dict(zip(names,np.c_[correct,wrong].tolist()))
            if label=="admit":
                assert (correct>=.81).all() and (wrong<=.01).all()
            key = tag+"/"+label
            bank[key] = a
            if w is not None:
                weights[key] = w
    np.savez(out.with_name("weights.npz"),**weights)
    out.with_name("plans.json").write_text(json.dumps(bank,default=lambda v:v.tolist(),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Frozen risks and new quiet-star CO bounds. Unions add profiles, isotope controls and pressure widths. No independent visits.")))


if __name__=="__main__":
    if sys.argv[1]=="extend":
        extend(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
