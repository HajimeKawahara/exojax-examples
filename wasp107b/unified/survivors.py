"""Collect the pre-specified checks for the low-methane comparison."""
import csv
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np

from detail import conditional
from full_pairs import distance, square
from low_points import ok
from model import SCALE
from passbands import U
from solve import best, contamination


def load(job,name):
    return json.loads((U/job/(name+".json")).read_text())


def ordinary(x):
    visit = min(1.,12.*min(y["smaller_tail"]["estimate"] for y in x["blocks"].values()))
    run = min(y["tail"]["lo"] for y in x["regions"].values())
    p = dict(total=x["tail"],visit=visit,run=run,native=x["native_scan"]["bonferroni"])
    assert (min(p.values())>.05)==ok(x)
    return p


def collect(powers,ranks,pairs,norm,*more):
    out = Path(os.environ["MCEG_RESULT"])
    _,op = conditional()
    points = load(powers,"points")
    group = load(pairs,"overlap")
    combined = load(ranks,"combined")
    for src in more:
        for k,row in load(src,"combined").items():
            orig = combined[k]
            assert row["n"]>orig["n"] and row["key"]==orig["key"]
            for stat in row["scores"]:
                np.testing.assert_allclose(row["scores"][stat],orig["scores"][stat],atol=1.e-7)
            combined[k] = row
    norms = load(norm,"scores")
    audit = {}
    fits,table = {},{}
    for key,r in points.items():
        if not r["best"]:
            continue
        job,name = key.rsplit("/",1)
        label = name.rsplit("_",1)[0]
        law = r["law"]
        axis = job+"/"+label
        audit.setdefault(job,load(job+"Check","checks"))
        fit = audit[job][label]
        cost = norms["/".join([job,job+"Check","noise"+law+"-full",r["tag"]])]
        x = best(job,label)
        fits[key] = x
        np.testing.assert_allclose([x.cost,fit["total"]],r["cost"],atol=1.e-6,rtol=0.)
        def tails(s):
            q = group[law+s]["models"][key]
            return [q[m]["maximum"]["tail"] for m in ("both","sum")]
        fixed = combined[axis+"/fixed"]
        local = combined[axis+"/local"]
        assert fixed["key"]==local["key"]==name
        np.testing.assert_allclose(fixed["scores"]["lines"],r["line"]["q"],atol=1.e-7)
        for m in ("both","sum"):
            expected = group[law]["models"][key][m]["maximum"]["stat"]
            np.testing.assert_allclose(fixed["scores"][m],expected,atol=1.e-7)
        f = {"fixed_"+k:v for k,v in ordinary(r["fixed"]).items()}
        t = {"local_"+k:v for k,v in ordinary(fit).items()}
        checks = dict(**f,**t,lines=r["line"]["joint"],peak=r["line"]["maximum"],
            both=tails("")[0],sum=tails("")[1],fixed_joint=fixed["p"],local_joint=local["p"],
            **{"local_"+m:local["marginal"][m] for m in ("lines","peak","both","sum")})
        k = min(checks,key=checks.get)
        table[key] = dict(key=key,law=law,temperature=x.p[1],tag=r["tag"],q=x.cost,rise=r["rise"],
            normalized=cost["normalized"],blocks=cost["block_total"],z_methane=r["line"]["z"][3],
            **checks,smallest=k,tail=checks[k],other_reductions=min(tails("Pegasus")+tails("tshirt")),
            basic=r["passes_basic"],eligible=r["passes_basic"] and checks[k]>.05)
    with out.with_name("candidates.csv").open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(next(iter(table.values()))))
        writer.writeheader()
        writer.writerows(table.values())
    retained = {}
    for a,b in combinations([k for k,v in table.items() if v["eligible"]],2):
        x,y = fits[a],fits[b]
        law = table[a]["law"]
        if table[b]["law"]!=law or x.p[1]!=y.p[1]:
            continue
        def amount(k):
            tag = table[k]["tag"]
            if tag.startswith("CO-") and "~" not in tag and "@" in tag:
                tag = tag.split("@")[1]
            if tag=="off":
                return 0.
            if tag.startswith("ppb"):
                return float(tag[3:])
            if "@" in tag:
                return float(tag.split("@")[1])
        l,h = amount(a),amount(b)
        if l is None or h is None or abs(h-l)<30.:
            continue
        if "@" in table[a]["tag"] and table[a]["tag"].split("@")[0]!=table[b]["tag"].split("@")[0]:
            continue
        scale = square((x.p[10:12]-y.p[10:12])/SCALE[10:12])
        quiet = lambda s:s.y/contamination(s.p,3400)
        data = distance(x.y-y.y,scale,law,op)
        retained[a+" "+b] = dict(contrast=abs(h-l),rise=max(table[k]["rise"] for k in (a,b)),
            law=law,fit=data,quiet=distance(quiet(x)-quiet(y),scale,law,op))
    ordered = sorted(retained,key=lambda k:(retained[k]["contrast"],retained[k]["rise"]))
    out.with_name("pairs.json").write_text(json.dumps({k:retained[k] for k in ordered}))
    out.write_text(json.dumps(dict(summary=f"{len(table)} profile optima. {len(ordered)} same-temperature pairs pass the primary residual tests before grid and start checks. One spent set of five visits.")))


if __name__=="__main__":
    collect(*sys.argv[1:])
