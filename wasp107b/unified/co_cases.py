"""Test the original CO thresholds on fixed abundance fits and controls."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from co_range import SHAPE
from co_risk import MODELS, U, contamination, design, read, wins


def cases(jobs):
    rows = read("uLevelProfiles","scores")
    for job in jobs:
        planets = read(job,"scores")
        with (U/(job+"All")/"candidates.csv").open() as stream:
            status = {r["key"].split("/")[1]:r for r in csv.DictReader(stream)}
        assert status.keys()==planets.keys()
        with np.load(U/job/"fits.npz") as f,np.load(U/job/"locked.npz") as g:
            for name,s in planets.items():
                d = status[name]
                k, = [m for m in MODELS if d["tag"].startswith(m)]
                label = "noiseThree-full"+SHAPE[k]+"_"
                r = rows[label+name.rsplit("_",1)[1]]
                rise = s["cost"]-min(x["cost"] for a,x in rows.items() if a.startswith(label))
                t = float(d["tail"])
                assert s["status"]>0
                np.testing.assert_allclose(float(d["q"]),s["cost"])
                a,b = np.array(s["p"]),np.array(r["p"])
                ok = t>.05 and s["optimality"]<5 and rise<=3.
                key = job+"/"+name
                yield key,dict(profile=k,ppm=10.**(a[5]+6.),temperature=a[1],rise=rise,
                    check=d["smallest"],tail=t,admit=bool(ok),ordinary=d["eligible"]=="True",
                    star=a[15:20].tolist(),spread=s["spread"]),(
                    f[name+"_y"]/contamination(a,3400),g[name]/contamination(b,3400))


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    names,values,spectra = zip(*cases(jobs))
    y = np.concatenate(spectra)
    for tag in ("native","means"):
        score,cov,_,_,rule,n = design(tag)
        prob = wins(score(y),cov,rule,n).reshape(len(names),2,3)
        for d,p in zip(values,prob,strict=True):
            i = MODELS.index(d["profile"])
            correct = p[:,i]
            wrong = np.delete(p,i,axis=1).sum(1)
            d[tag] = np.c_[correct,wrong,p].tolist()
        print(tag,n,sum(d["admit"] for d in values),flush=True)
    out.with_name("risks.json").write_text(json.dumps(dict(zip(names,values)),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Power, any false declaration and each of upper, deep and uniform CO at the old counts. Rows give refitted planets and CO-only perturbations. Quiet star.")))


if __name__=="__main__":
    run(*sys.argv[1:])
