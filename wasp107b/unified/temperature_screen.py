"""Collect temperature minima and both levels of the methane sensitivity check."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from admission import read, U
from detail import conditional
from full_pairs import distance, square, SCALE


def review(job):
    fits = read(job,"scores")
    fixed = read(job+"Contrast","point")["tests"]
    local = read(job+"ContrastLocal","local")["tests"]
    levels = read(job+"Positions","levels")
    with (U/(job+"All")/"candidates.csv").open() as f:
        cases = list(csv.DictReader(f))
    for r in cases:
        key,tag = r["key"],r["tag"]
        name = key.split("/")[1]
        prefix = "noise"+r["law"]+"-full"
        label = prefix+tag
        assert name.rsplit("_",1)[0]==label and key.startswith(job+"/")
        costs = {int(k[-3:]):x["cost"] for k,x in fits.items() if k[:-4]==label}
        q = min(costs.values())
        assert q==float(r["q"])==fits[name]["cost"]
        p = local[job+"/"+key]
        a,b = [levels["/".join([job,prefix,tag,k])] for k in ("fixed","local")]
        assert a["fit"]==b["fit"]==name and a["positions"]==b["positions"]==3248
        def both(t):
            return min(a[t]["estimate"],b[t]["estimate"])
        group,_,amount = tag.partition("@")
        if group in ("off","ppb30","free"):
            group,amount = "uniform",{"free":"","ppb30":"30","off":"0"}[group]
        methane = 10.**(fits[name]["p"][6]+9.)
        if amount:
            assert abs(methane-int(amount))<1.e-7
        yield dict(job=job,profile=group,methane_ppb=amount or "free",input_ppb=methane,
            label=name,temperature=int(name[-3:]),q=q,q510=costs[510],q545=costs.get(545),
            spread=fits[name]["spread"],primary=float(r["tail"]),eligible=r["eligible"]=="True",
            fixed64=fixed[key]["max_tail"],local64=p["tail"],contrast=p["peak"],z=p["score"],
            levels=both("fixed"),shifted=both("shift_fixed"),search=both("peak"))


def across(rows,op,out):
    from full_pairs import contamination
    from itertools import combinations
    pairs = {}
    for a,b in combinations([r for r in rows if r["inside"]],2):
        if a["temperature"]!=b["temperature"] or {a["methane_ppb"],b["methane_ppb"]}!={"0","30"}:
            continue
        if "uDualGrid" in (a["job"],b["job"]):
            continue
        def state(r):
            job,key = r["job"],r["label"]
            with np.load(U/job/"fits.npz") as data:
                y = data[key+"_y"]
            p = np.array(read(job,"scores")[key]["p"])
            return p[10:12],y,y/contamination(p,3400)
        p,y,c = state(a)
        q,x,d = state(b)
        scale = square((p-q)/SCALE[10:12])
        name = " ".join(r["job"]+"/"+r["label"] for r in (a,b))
        pairs[name] = dict(fitted=distance(y-x,scale,"Three",op),
                           quiet=distance(c-d,scale,"Three",op))
    out.with_name("pairs.json").write_text(json.dumps(pairs,allow_nan=False))


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    rows = [r for j in jobs for r in review(j)]
    best = {}
    for r in rows:
        if r["methane_ppb"]=="free":
            name = r["profile"]
            best[name] = min(r["q"],best.get(name,r["q"]))
    _,op = conditional()
    for job,profile in {(r["job"],r["profile"]) for r in rows}:
        group = [r for r in rows if r["job"]==job and r["profile"]==profile]
        assert sorted(r["methane_ppb"] for r in group)==["0","30","free"]
        fits = read(job,"scores")
        labels = [r["label"] for r in group if r["methane_ppb"]!="free"]
        with np.load(U/job/"fits.npz") as data:
            def compare(a,b):
                delta = np.subtract(fits[a]["p"][10:12],fits[b]["p"][10:12])
                return distance(data[a+"_y"]-data[b+"_y"],square(delta/SCALE[10:12]),"Three",op)
            selected = compare(*labels)
            for r in group:
                keys = [name[:-3]+str(r["temperature"]) for name in labels]
                same = compare(*keys)
                x = same["tests"]
                r.update(selected_power=selected["power_with_constraints"],
                    matched_power=same["power_with_constraints"],
                    matched_cost=max(fits[k]["cost"] for k in keys),
                    fraction_extra=(x["detail"]["distance"]/x["columns"]["distance"])**2)
                if keys==labels:
                    assert abs(r["selected_power"]-r["matched_power"])<1.e-9
    base = min(best.values())
    for r in rows:
        r["rise_within"] = r["q"]-best[r["profile"]]
        r["rise_all"] = r["q"]-base
        r["inside"] = (r["eligible"] and r["rise_all"]<=3. and
            min(r[k] for k in ("fixed64","local64","levels","search"))>.05)
    if "uDualControl" in jobs:
        across(rows,op,out)
    with out.with_name("comparison.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.write_text(json.dumps(dict(summary=f"{len(rows)} temperature optima. Q reference {base:.6f} among {len(best)} physical profiles. Check equal temperatures and numerical stability separately. Shifted bands remain supplementary.")))


if __name__=="__main__":
    run(*sys.argv[1:])
