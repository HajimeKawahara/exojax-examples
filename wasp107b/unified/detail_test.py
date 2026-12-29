"""Summarize the paired measurement in both insertion orders on matched support."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from odds_table import compare, read, supported, U


def run(*sources):
    dest = Path(os.environ["MCEG_RESULT"])
    with (U/"uTableAll/integrals.csv").open() as f:
        original = {(v["source"],v["view"]):[float(v[k]) for k in ("log_z","ess","peak","sd")]
                    for v in csv.DictReader(f)}
    groups,results = {},{}
    change = np.zeros(3)
    for coarse,dense in zip(sources[::2],sources[1::2],strict=True):
        a,b = [read(j,"detail") for j in (coarse,dense)]
        assert a.keys()==b.keys()
        for src,obj in b.items():
            assert obj["dim"]==2478
            for law,v in obj["values"].items():
                old = a[src]["values"][law]
                q = v["integrals"]
                endpoints = ("means","pair","rest","native")
                delta = [abs(old[k]-v[k]) for k in ("axis_p","radius_p","combined_p")]
                diff = np.array(q)-old["integrals"]
                change = np.maximum(change,[max(delta),max(abs(diff[:,0])),max(abs(diff[:,1]))])
                assert old["supported"]==v["supported"]
                for k,w in zip(endpoints,q,strict=True):
                    if (src,law+"-"+k) in original:
                        np.testing.assert_allclose(w,original[src,law+"-"+k],atol=1.e-6,rtol=1.e-7)
                by_model = groups.setdefault(law,dict(gas={},noCH4={}))
                record = by_model[obj["model"]]
                assert src not in record
                record[src] = dict(zip(endpoints,q,strict=True))
        for law,s in groups.items():
            if coarse!=sources[0] and law!="Edge":
                continue
            paths = [("native","means"),("pair","means"),("native","rest"),
                     ("rest","means"),("native","pair")]
            title = law+"/"+str(len(s["gas"]))+"x"+str(len(s["noCH4"]))
            rows = list(compare(s["gas"],s["noCH4"],paths))
            tests = {}
            for full,x in s["gas"].items():
                for drop,y in s["noCH4"].items():
                    if not all(supported(v) for a in (x,y) for v in a.values()):
                        continue
                    d = {k:x[k][0]-y[k][0] for k in x}
                    total,first,last,others,remainder = [d[k]-d[q] for k,q in paths]
                    np.testing.assert_allclose([first+remainder,last+others],total,atol=1.e-8)
                    tests[full+"/"+drop] = dict(total=total,first=first,last=last,
                        dominant=bool(total<0 and max(first,last)<.5*total))
            results[title] = dict(comparisons=rows,complete=tests)
            print(title,len(tests),sum(r["dominant"] for r in tests.values()),flush=True)
    assert change[0]<1.e-5 and change[1]<.00025
    dest.with_name("orders.json").write_text(json.dumps(dict(
        change=change.tolist(),results=results),allow_nan=False,default=lambda v:v.item()))
    dest.write_text(json.dumps(dict(summary="Add the line pair first and last, preserving both terms and checking every supported pairing.")))


if __name__=="__main__":
    run(*sys.argv[1:])
