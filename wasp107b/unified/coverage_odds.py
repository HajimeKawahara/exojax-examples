"""Sensitivity of the three shared Edge estimates to independent support."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from odds_table import compare, read, supported, U

VIEWS = ["Edge-native","Edge-means","Edge-sing"]


def group(src):
    with (U/src/"regions.csv").open() as f:
        rows = list(csv.DictReader(f))
    names = dict.fromkeys(r["target"] for r in rows)
    result = {}
    flag = set()
    for job in names:
        ref = read(job,"reference")
        x = np.stack([ref[k] for k in ("log_z","ess","peak","error")],axis=1)
        result[job] = dict(zip(ref["labels"],x))
        for view in VIEWS:
            q = [r for r in rows if r["target"]==job and r["view"]==view and float(r["cut"])==.1
                 and r["source_ok"]==r["target_ok"]=="True"]
            if sum(float(r["mass"])>.1 for r in q)>=2:
                flag.add((job,view))
    return result,flag


def run(model,gas,omit):
    out = Path(os.environ["MCEG_RESULT"])
    full,a = group(gas)
    other,b = group(omit)
    flags = a|b
    with (U/"uTableAll"/"comparisons.csv").open() as f:
        old = {(r["view"],r["relative_to"]):r for r in csv.DictReader(f) if r["model"]==model}
    n,m,s = VIEWS
    rows = []
    for key,base in ((n,""),(m,""),(s,""),(n,m),(s,m),(s,n)):
        for scope in ("initial","focused","all","sensitivity","initial_sensitivity"):
            def retain(values):
                def keep(src):
                    focused = src.startswith("uCommon")
                    if scope.startswith("initial") and focused or scope=="focused" and not focused:
                        return False
                    return not scope.endswith("sensitivity") or not any((src,k) in flags for k in (key,base))
                return {src:d for src,d in values.items() if keep(src)}
            g,r = retain(full),retain(other)
            d, = compare(g,r,[(key,base)])
            if scope=="initial" and (key,base) in old:
                prev = old[key,base]
                for field in ("low","high","pooled"):
                    if d[field] is None:
                        assert not prev[field]
                    else:
                        np.testing.assert_allclose(float(prev[field]),d[field],atol=1.e-7,rtol=0.)
            rows.append(dict(sample=scope,**d))
    with out.with_name("comparison.csv").open("w") as f:
        t = csv.DictWriter(f,fieldnames=rows[0].keys())
        t.writeheader()
        t.writerows(rows)
    print(sorted(flags),flush=True)
    out.write_text(json.dumps(dict(summary="Initial, focused and pooled Edge comparisons with an additional guide coverage sensitivity check.")))


def abundances(src,inventory):
    from gas_odds import tables
    out = Path(os.environ["MCEG_RESULT"])
    data,flags = group(src)
    atoms = read(inventory,"elements")["1.0"]
    old = read("uGasFCleanAtoms","elements")["1.0"]["uGasFRef"]
    with (U/"uAbundances"/"abundances.csv").open() as f:
        start = {("uGas"+v["run"]+"Ref",v["case"],v["gas"]):np.array(
            [v[k+"_log10"] for k in ("lower","central","upper")],float)
            for v in csv.DictReader(f) if v["run"]!="published"}
    assert len(start)==36
    rows = []
    for job,values in data.items():
        with np.load(U/job/"draws.npz") as a:
            ids = [list(values).index(k) for k in VIEWS]
            table = tables("gas",a["p"],a["lw"][:,ids])["base"]
        for i,k in enumerate(VIEWS):
            np.testing.assert_allclose(table["ess"][i],values[k][1],rtol=1.e-8)
            summary = {key:v[i] for key,v in table["quantile"].items()}
            summary["C/O"] = atoms[job][k]["C/O"]
            if job=="uGasFRef":
                np.testing.assert_allclose(summary["C/O"],old[k]["C/O"])
            for name,percentile in summary.items():
                key = job,k,name
                if key in start:
                    np.testing.assert_allclose(percentile,start.pop(key),atol=1.e-9,rtol=0.)
                rows.append(dict(job=job,view=k,species=name,lower=percentile[0],
                    median=percentile[1],upper=percentile[2],supported=supported(values[k]),
                    warning=(job,k) in flags,above_ppm=table["methane_above_1"][i],
                    mean_T=table["mean_T"][i]))
    assert not start
    with out.with_name("abundances.csv").open("w") as f:
        t = csv.DictWriter(f,fieldnames=rows[0].keys())
        t.writeheader()
        t.writerows(rows)
    out.write_text(json.dumps(dict(summary="Edge abundance percentiles and coverage flags on all completed gas integrations including focused guides.")))


if __name__=="__main__":
    if sys.argv[1]=="abundances":
        abundances(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
