"""Scan and ideal power at specified low methane and depleted atmospheres."""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

from detail import conditional, layout
from errors import selected
from full_pairs import distance, square
from model import SCALE
from nearby import check, joint_check, best, U


def ok(r):
    visit = min(12*b["smaller_tail"]["estimate"] for b in r["blocks"].values())
    region = min(b["tail"]["lo"] for b in r["regions"].values())
    return bool(min(visit,region,r["native_scan"]["bonferroni"],r["tail"])>.05)


def run(source,*jobs):
    dest = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    joint_check.N = 30000
    tests = json.loads((U/source/"tests.json").read_text())["tests"]
    points,records,comparisons = {},{},{}
    for job in jobs:
        stats = json.loads((U/job/"scores.json").read_text())
        checks = json.loads((U/(job+("Verify" if job=="uLowMix" else "Check"))/"checks.json").read_text())
        with np.load(U/job/"fits.npz") as f:
            for key,a in stats.items():
                label = key.rsplit("_",1)[0]
                assert label in checks
                law,tag = label[5:].split("-full")
                base = {"Mix":"uCrossLaw","Transfer":"uWide"}.get(law,"uScaleRefits")
                ref = (best(job,"noise"+law+"-fullfree") if law.startswith(("Short","MIRI","Camera")) else
                       best(base,"noise"+law+"-fullCS2+loss285+limited"))
                rise = a["cost"]-ref.cost
                v = selected(law+"-full")
                p = np.array(a["p"])
                y = f[key+"_y"]
                r = check(v,key,y,p)
                np.testing.assert_allclose(r["total"],a["cost"],atol=1.e-6,rtol=0.)
                assert r["ok"]==ok(r)
                k = job+"/"+key
                fit = checks[label]
                good = (a["status"]>0 and a["optimality"]<5 and ok(fit) and
                        ok(r) and tests[k]["ok"] and rise<=3.)
                resid = obs.data-y[ix]
                q = [square(t@resid) for t in (op.bin_operator,op.T)]
                np.testing.assert_allclose(sum(q),square(obs.white(resid)),atol=1.e-6,rtol=0.)
                records[k] = dict(law=law,tag=tag,temperature=p[1],cost=a["cost"],rise=rise,
                    native=q,global_fit=ok(fit),line=tests[k],fixed=r,
                    best=bool(key==str(f[label+"_best"])),passes_basic=bool(good))
                if good:
                    points[k] = p,y
        print(job,len(records),len(points),flush=True)
    # Compare the best of the remaining points at each profile, even when
    # another temperature with lower total Q was ruled out by the line test.
    keep = {}
    for name in sorted(points,key=lambda i:records[i]["cost"]):
        r = records[name]
        keep.setdefault((r["law"],r["tag"]),name)
    for a,b in combinations(keep.values(),2):
        law = records[a]["law"]
        if law!=records[b]["law"]:
            continue
        (p,y),(z,x) = points[a],points[b]
        scale = square((p[10:12]-z[10:12])/SCALE[10:12])
        key = "/".join((law,records[a]["tag"],records[b]["tag"]))
        info = {k:distance(y-x,scale,k,op) for k in dict.fromkeys(("Mix","Transfer",law))}
        comparisons[key] = dict(members=[a,b],distances=info)
    dest.with_name("points.json").write_text(json.dumps(records))
    dest.with_name("powers.json").write_text(json.dumps(comparisons))
    dest.write_text(json.dumps(dict(summary="Fixed pressure laws or uniform methane. Powers conditional on passing basic fixed, local and line checks only. Apply the camera coincidence test and numerical checks separately.")))


if __name__=="__main__":
    run(*sys.argv[1:])
