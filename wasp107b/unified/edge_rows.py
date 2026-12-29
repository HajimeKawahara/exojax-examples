"""Restore 13 G395H columns and 11 MIRI measurements in both orders."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import estimate, selected, summarize, visit, U
from odds_table import compare, read


CASES = {"Three":"0/1","EqualHalf":"0.5/0.5","Edge":"0.5/0"}


def collect(src,previous):
    ref = read(src,"reference")
    with np.load(U/src/"draws.npz") as f:
        y,pi = f["y"],f["pi"][f["take"]]
        native,full = (f["lw"]+ref["log_z"])[:,[0,9]].T
    small,wide = selected("Edge"),selected("Edge-full")
    for k,n in (("MIRI",11),("G395H",13)):
        a,b = small.obs[k],wide.obs[k]
        assert b.mask.all() and (~a.mask).sum()==n
        np.testing.assert_array_equal(a.wave,b.wave[a.mask])
        np.testing.assert_allclose(a.cov,b.cov[np.ix_(a.mask,a.mask)],atol=1.e-8,rtol=0.)

    def value(s,k="F322W2"):
        return visit(y,s.ix[k],s.obs[k])[0]

    v = wide.obs["MIRI"]
    red = visit(y,wide.ix["MIRI"],v,v.wave>12.)[0]
    np.testing.assert_allclose(red,value(small,"MIRI"),atol=1.e-7,rtol=0.)
    miri = value(wide,"MIRI")-red
    g395h = full-native-miri
    # Integrate stellar coverage for each visit. The remaining
    # Gaussian constants are identical under both gas hypotheses.
    base = value(small)
    data = {}
    for law,tag in CASES.items():
        obs = selected(law)
        d = value(obs)-base-obs.obs["F322W2"].logdet/2.
        a,b = native+d,full+d
        np.testing.assert_allclose(a+g395h+miri,b,atol=1.e-8,rtol=0.)
        np.testing.assert_allclose(a+miri+g395h,b,atol=1.e-8,rtol=0.)
        totals = np.stack([a,a+miri,a+g395h,b],axis=1)
        est = summarize(totals)
        _,cov = estimate(totals+np.log(pi[:,None]),pi)
        for i,key in enumerate(("native","MIRI","G395H","full")):
            row = [est.log_z[i],est.ess[i],est.peak[i],np.sqrt(cov[i,i])]
            if key in ("native","full"):
                old = previous[src,"primary/double/"+tag+"/"+key+"/all"]
                np.testing.assert_allclose(row,old,atol=1.e-6,rtol=0.)
            data[law+"-"+key] = row
    print(src,len(y),flush=True)
    return ref["model"],data


def run(camera,*sources):
    out = Path(os.environ["MCEG_RESULT"])
    with (U/camera/"camera.csv").open() as f:
        old = {(r["source"],r["view"]):[float(r[k]) for k in ("log_z","ess","peak","sd")]
               for r in csv.DictReader(f)}
    assert {src for src,key in old}==set(sources)
    groups = {}
    for src in sources:
        model,data = collect(src,old)
        groups.setdefault(model,{})[src] = data
    gas = groups.pop("gas")
    assert len(groups)==1
    pairs = []
    for law in CASES:
        n,m,g,b = [law+"-"+k for k in ("native","MIRI","G395H","full")]
        pairs.extend([(b,n),(m,n),(g,n),(b,m),(b,g)])
    results = list(compare(gas,next(iter(groups.values())),pairs))
    out.with_name("changes.json").write_text(json.dumps(
        dict(gas=gas,other=groups,changes=results),allow_nan=False,default=lambda x:x.item()))
    out.write_text(json.dumps(dict(summary="Separate the two coverage changes on the same transits. Check pairing ranges before comparing estimates.")))


if __name__=="__main__":
    run(*sys.argv[1:])
