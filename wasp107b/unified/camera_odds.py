"""Compare the same methane models with and without 25 disputed camera rows."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from odds_table import compare, read, supported


def collect(src):
    ref = read(src,"reference")
    stats = read(ref["source"],"stats")
    assert stats["done"] and stats["usable"] and stats["model"]==ref["model"]
    a,b = [read(src[:-3]+"Camera"+k,"calibration") for k in ("Grid","Scales")]
    assert a["source"]==b["source"]==src
    assert a["views"]==b["views"]==["native","means","sing","full"]
    ids = [0,1,2,9]
    check = b["data"]["primary"]["records"]["0.5/0"]
    constant = np.asarray(ref["log_z"])[ids]-check["log_z"][1]
    np.testing.assert_allclose(constant,constant[0],rtol=0.,atol=1.e-7)
    for k,s in (("ess","ess"),("peak","peak"),("error","sd")):
        np.testing.assert_allclose(np.asarray(ref[k])[ids],check[s][1],rtol=1.e-7,atol=1.e-7)
    rows,views = {},[]
    for camera,x in a["data"].items():
        y = b["data"][camera]
        assert x["n"]==y["n"]==25
        for l,r in [("0/0","0/0"),*((f"{i}/{n}",f"{i}/0" if n==8 else f"0/{i}")
                                    for i in (0.5,1,2) for n in (3,8))]:
            for key in ("log_z","conditional","ess","sd","peak","percentiles"):
                np.testing.assert_allclose(x["records"][l][key],y["records"][r][key],
                                           atol=1.e-7,rtol=1.e-8)
        for test,m in (("single",x),("double",y)):
            for variant,d in m["records"].items():
                z = np.array(d["log_z"])
                np.testing.assert_allclose(z[1]-z[0]-12.5*np.log(2.*np.pi),
                                           d["conditional"],atol=1.e-7,rtol=0.)
                for j,kind in enumerate(a["views"]):
                    prefix = "/".join([camera,test,variant])
                    name = prefix+"/"+kind
                    for i,use in enumerate(("train","all")):
                        key = name+"/"+use
                        rows[key] = np.array([d[q][i][j] for q in ("log_z","ess","peak","sd")])
                        assert np.isfinite(rows[key]).all()
                        views.append((key,""))
                        if kind in ("native","sing"):
                            views.append((key,prefix+"/means/"+use))
                        elif kind=="full":
                            views.append((key,prefix+"/native/"+use))
                    views.append((name+"/all",name+"/train"))
    return ref["model"],stats["seed"],constant[0],rows,views


def run(*sources):
    out = Path(os.environ["MCEG_RESULT"])
    cases,info,shifts,seed = {},[],[],set()
    tests = None
    for src in sources:
        model,i,d,r,v = collect(src)
        assert i not in seed and model in ("noCH4","noCO","noCS2","gas")
        seed.add(i)
        shifts.append(d)
        assert tests is None or v==tests
        tests = v
        cases.setdefault(model,{})[src] = r
        for k,value in r.items():
            info.append(dict(source=src,model=model,view=k,log_z=value[0],ess=value[1],
                             peak=value[2],sd=value[3],supported=supported(value)))
    np.testing.assert_allclose(shifts,shifts[0],rtol=0.,atol=1.e-7)
    gas = cases.pop("gas")
    assert len(cases)<=1
    omission = next(iter(cases),None)
    table = list(compare(gas,cases.get(omission,gas),tests))
    if omission is None:
        assert all(abs(k["pooled"] or 0.)<1.e-9 for k in table)
    for name,rows in (("camera",info),("comparisons",table)):
        with out.with_name(name+".csv").open("w",newline="") as f:
            w = csv.DictWriter(f,list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    label = "Gas versus "+omission if omission else "Arithmetic check, same model"
    out.write_text(json.dumps(dict(summary=label+". Three camera reductions examined separately. Check numerical support and the 25-channel selection before interpretation.")))


if __name__=="__main__":
    run(*sys.argv[1:])
