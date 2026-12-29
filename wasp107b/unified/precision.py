"""Re-evaluate the ability to distinguish close pairs on a finer grid."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from detail import conditional
from errors import selected
from full_pairs import distance, square
from marginal import Atmosphere
from model import SCALE, START
from nearby import check, joint_check
from passbands import U
from solve import activity


def predictions(source,grid,temps,filters="all"):
    dest = Path(os.environ["MCEG_RESULT"])
    selected_t = list(map(int,temps.split(",")))
    ip = {"Grid":"uIP","High":"uIPHigh","Fine":"uIPFine","FineOther":"uIPFine"}[grid]
    engine = Atmosphere(grid,limit=1,response=ip)
    with np.load(U/ip/"stellar.npz") as star:
        c = star["ratios"][:,list(star["temp"]).index(3400)]-1.
    ix = activity(3400)[0]
    table = json.loads((U/source/"pairs.json").read_text())
    values = {}
    for t in selected_t:
        engine.load.cache_clear()
        engine.load(t)
        for name,v in table.items():
            if int(name.split("/")[2])!=t or (filters!="all" and name not in filters.split(",")):
                continue
            info = json.loads((U/v["job"]/"scores.json").read_text())
            for label in v["keys"]:
                p = np.array(info[label]["p"])
                assert p[1]==t
                f = p[15:20][ix]
                mix = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
                values[label] = np.asarray(engine(p))*mix
            print(grid,name,flush=True)
    assert values and all(np.isfinite(v).all() for v in values.values())
    np.savez(dest.with_name("forecasts.npz"),**values)
    dest.write_text(json.dumps(dict(summary="Denser spectra at precisely the same candidate parameters.")))


def compare(source,*jobs):
    dest = Path(os.environ["MCEG_RESULT"])
    _,op = conditional()
    joint_check.N = 30000
    rows = {}
    table = json.loads((U/source/"pairs.json").read_text())
    for job in jobs:
        forecasts = dict(np.load(U/job/"forecasts.npz"))
        for name,v in table.items():
            if v["keys"][0] not in forecasts:
                continue
            law = name.split("/")[0]
            obs = selected(law+"-full")
            stats = json.loads((U/v["job"]/"scores.json").read_text())
            pair,checks = [],[]
            with np.load(U/v["job"]/"fits.npz") as old:
                for label in v["keys"]:
                    p = np.array(stats[label]["p"])
                    y = forecasts[label]
                    delta = y-old[label+"_y"]
                    r = check(obs,label,y,p)
                    r.update(change=r["total"]-stats[label]["cost"],peak=np.max(abs(delta)),
                             norm=np.linalg.norm(obs.white(obs.observe(delta))))
                    if job=="uNearGrid":
                        assert r["peak"]<2.e-5 and abs(r["change"])<2.e-5
                    checks.append(r)
                    pair.append((p,y))
            (p,a),(q,b) = pair
            scale = square((p[10:12]-q[10:12])/SCALE[10:12])
            dist = {k:distance(a-b,scale,k,op) for k in v["distances"]}
            rows[job+"/"+name] = dict(checks=checks,distances=dist)
    assert rows
    dest.with_name("changes.json").write_text(json.dumps(rows))
    dest.write_text(json.dumps(dict(summary="Numerical sensitivity of fixed-state tests. Costs of the original best fits were not reoptimized on this grid.")))


if __name__=="__main__":
    (compare if sys.argv[1]=="compare" else predictions)(*sys.argv[2:])
