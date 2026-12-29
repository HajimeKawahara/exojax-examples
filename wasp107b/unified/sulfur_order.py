"""Compare CS2 predictions when either observed band is restored first."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from odds_table import compare, read, supported


def load(sources):
    models,constants,seeds = {"gas":{}, "noCS2":{}},{},set()
    for src in sources:
        r = read(src,"reference")
        state = read(r["source"],"stats")
        assert state["done"] and state["seed"] not in seeds
        seeds.add(state["seed"])
        data = {}
        for key,d in read(src[:-3]+"Forecast","predictions").items():
            law,band = key.split("-")
            base = law+("-full" if band.startswith("red") else "-native")
            i = r["labels"].index(base)
            data[base] = [r[k][i] for k in ("log_z","ess","peak","error")]
            for j,name in enumerate(("ess","peak","selection_sd"),1):
                np.testing.assert_allclose(data[base][j],d[name][0],rtol=1.e-7,atol=1.e-8)
            data[key] = [d["log_train"],d["ess"][1],d["peak"][1],d["selection_sd"][1]]
            c = d["logp"]+d["log_train"]-data[base][0]
            assert abs(c-constants.setdefault(key,c))<1.e-7
        models[r["model"]][src] = data
    return models,constants


def cases(models,c,law):
    k = lambda s: law+"-"+s
    a,b,t,y = map(k,("four","six","both","native"))
    assert abs(c[a]+c[b]-c[t])<1.e-7
    views = [(y,""),(y,a),(y,b),(y,t),(b,t),(a,t),(y,k("previous"))]
    views += [(k("full"),k("red"+limit)) for limit in ("11","12")]
    for row in compare(*models.values(),views):
        dest,base = row["view"],row["relative_to"]
        if base and row["pooled"] is not None:
            for group,label in zip(models.values(),("full","omission")):
                names = row[label].split()
                delta = logsumexp([group[s][dest][0] for s in names])-logsumexp([group[s][base][0] for s in names])
                row[label+"_logp"] = delta+c[base]-c.get(dest,0.)
            assert abs(row["full_logp"]-row["omission_logp"]-row["pooled"])<1.e-7
        yield row

    keep = [[s for s,d in group.items() if all(supported(d[v]) for v in (a,b,t,y))]
            for group in models.values()]
    row = dict(view=k("interaction"),relative_to="",full=" ".join(keep[0]),
               omission=" ".join(keep[1]),stable=False)
    if all(keep):
        def interaction(x):
            four,six,both,all_rows = x
            u,v = six-both,all_rows-six
            w,z = four-both,all_rows-four
            assert abs((u+v)-(w+z))<1.e-8
            return z-u
        x,y = [np.array([[g[s][v][0] for v in (a,b,t,y)] for s in names])
               for g,names in zip(models.values(),keep)]
        pairs = [interaction(i-j) for i in x for j in y]
        row.update(pooled=interaction(logsumexp(x,0)-logsumexp(y,0)),pair_range=np.ptp(pairs),
                   low=min(pairs),high=max(pairs),stable=min(map(len,keep))>=2 and np.ptp(pairs)<.5)
    yield row


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    rows = []
    for i,src in enumerate(sys.argv[1:]):
        models,c = load(src.split(","))
        for law in ("Edge","Transfer"):
            rows.extend(dict(sample=i,**r) for r in cases(models,c,law))
    with out.with_name("predictions.csv").open("w",newline="") as fp:
        writer = csv.DictWriter(fp,list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    out.write_text(json.dumps(dict(summary="CS2 band restorations on spent measurements. Retain unsupported forecasts.")))
