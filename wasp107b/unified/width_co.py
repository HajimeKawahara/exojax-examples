"""Use the two CO tests and their original thresholds on the width controls."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from co_family import evaluate
from co_risk import U, read, limits, design, quiet, wins, contamination
from co_sets import families

TAGS = ("CO-upper-4-30","CO-deep-4-30","ppb30")


def spectra(jobs):
    for j in jobs:
        with np.load(U/j/"fits.npz") as f:
            for k,row in read(j,"scores").items():
                label = k.split("~")[1][:-4]
                if label in TAGS:
                    p = np.asarray(row["p"])
                    np.testing.assert_allclose(p[[1,6]],[510.,np.log10(3.e-8)])
                    group = "full" if k.startswith("noiseThree-full") else "other"
                    yield group,TAGS.index(label),j+"/"+k,f[k+"_y"]/contamination(p,3400)
    with np.load(U/"uWidthsCheck/shifts.npz") as shifts:
        for i,label in enumerate(TAGS):
            j = "uWeakRetry" if i==2 else "uLevelProfiles"
            key = "noiseThree-full"+label+"_510"
            p = np.array(read(j,"scores")[key]["p"])
            with np.load(U/j/"fits.npz") as f:
                y = f[key+"_y"]
            for k in shifts:
                scale,gas,name = k.split("/")
                if name==label and gas in ("CO","CO2def","H2O"):
                    if float(scale)==1 and gas!="CO":
                        continue
                    yield "fixed",i,k,(y+shifts[k])/contamination(p,3400)


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    data = list(spectra(jobs))
    assert len(data)==69
    truth = np.array([i for _,i,_,_ in data])
    y = np.stack([v for _,_,_,v in data])
    results,weights = {},{}
    for tag in ("native","means"):
        for fn in (design,quiet):
            s,c,lo,hi,r,n = fn(tag)
            limits(tag,s,c,lo,hi,r,n)
            p = wins(s(y),c,r,n)
            v = p[np.arange(len(truth)),truth]
            summary = {k:[a,b-a,1.-b] for (_,_,k,_),a,b in zip(data,v,p.sum(1),strict=True)}
            assert len(summary)==len(data)
            results[tag+"/"+fn.__name__] = dict(visits=n,risks=summary)
        groups = families("",0.,[])
        for name in ("full","fixed","other"):
            for group,i,k,y0 in data:
                if group==name:
                    groups[i][k] = y0
            key = tag+"/"+name
            results[key],w = evaluate(tag,"",0.,[],groups)
            if w is not None:
                weights[key] = w
    out.with_name("plans.json").write_text(json.dumps(results,default=lambda a:a.tolist(),allow_nan=False))
    np.savez(out.with_name("weights.npz"),**weights)
    out.write_text(json.dumps(dict(summary="CO pressure tests across width choices. Correct, wrong and undecided with a quiet star. Cumulative extensions of the original nine examples.")))


if __name__=="__main__":
    run(*sys.argv[1:])
