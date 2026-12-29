"""Integrate gas removals on identical priors, with support and seed diagnostics."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from marginal import LABELS, REMOVE
from passbands import U
from strata import INDEX, CAP, NAMES

sys.path.insert(0,str(U/"depot/methods/shared_evidence"))
from integrals import summarize


def read(job):
    reference = (U/job/"reference.json").exists()
    key = "reference" if reference else "stats"
    row = json.loads((U/job/(key+".json")).read_text())
    if reference:
        original = json.loads((U/row["source"]/"stats.json").read_text())
    else:
        original = row
        assert row.get("grid","Grid")=="Grid"
    assert row["labels"]==LABELS and original["explored"] and original["usable"]
    with np.load(U/job/("draws.npz" if reference else "posterior.npz")) as data:
        p = data["p"]
        mass = data["lw"]+row["log_z"]
    np.testing.assert_allclose(summarize(mass).log_z,row["log_z"],atol=1.e-9,rtol=0.)
    return row["model"],original["seed"],p,mass


def conditions(model,p,individual=False):
    yield "base",np.ones(len(p),bool),0.
    yield "central",(p[:,1]>=450.)&(p[:,1]<=580.),np.log(7./5.)
    active = np.array(INDEX)!=REMOVE[model] if REMOVE[model] is not None else np.ones(len(INDEX),bool)
    cap = np.array(CAP)[active]
    for x in (-9.,-8.):
        keep = (p[:,np.array(INDEX)[active]]>=x).all(1)
        yield f"floor{int(x)}",keep,np.log((cap+12.)/(cap-x)).sum()


    if individual:
        for x in (-9.,-8.,-7.):
            free = model!="noCH4"
            keep = p[:,6]>=x if free else np.ones(len(p),bool)
            change = np.log((CAP[3]+12.)/(CAP[3]-x)) if free else 0.
            yield f"methane{int(x)}",keep,change


def tables(model,p,m):
    result = {}
    for label,mask,adjust in conditions(model,p):
        if not mask.any():
            continue
        est = summarize(m[mask]+adjust)
        w = np.exp(est.log_weights)
        record = dict(log_z=est.log_z.tolist(),ess=est.ess.tolist(),peak=est.peak.tolist())
        if label=="base":
            gas = 10.**p[:,INDEX]
            carbon = gas[:,3]+gas[:,7]
            values = dict(zip(NAMES,p[:,INDEX].T))
            values.update(T=p[:,1],color=p[:,14],CO2_H2O=p[:,4]-p[:,3],
                          CO_CO2=p[:,5]-p[:,4],
                          log_supply=np.log10(carbon),fraction=gas[:,7]/carbon)
            quant = lambda a:[np.quantile(a,[.16,.5,.84],method="inverted_cdf",weights=b).tolist() for b in w.T]
            record.update(mean_T=(w.T@p[:,1]).tolist(),edge_T=(w.T@(p[:,1:2]==[410,630])).tolist(),
                          quantile={k:quant(a) for k,a in values.items()},
                          methane_above_1=(w.T@(p[:,6]>=-6.)).tolist(),
                          cs2_above_point1=(w.T@(p[:,22]>-7.)).tolist())
        result[label] = record
    return result


def combine(entries):
    group = {}
    for j in entries:
        model,seed,p,m = read(j)
        assert model not in group or seed not in group[model]
        group.setdefault(model,{})[seed] = (p,m)
    assert len(set(len(g) for g in group.values()))==1
    total = {}
    for model,runs in group.items():
        p,m = [np.concatenate(x) for x in zip(*runs.values())]
        total[model] = tables(model,p,m-np.log(len(runs)))
    return total


def differences(rows):
    a = rows["gas"]
    out = {}
    for model,b in rows.items():
        if model=="gas":
            continue
        out[model] = {}
        for key in a.keys()&b.keys():
            d = np.array(a[key]["log_z"])-b[key]["log_z"]
            out[model][key] = dict(bf=d.tolist(),extra=(d[:9:3]-d[1:9:3]).tolist())
    return out


def run(*pairs):
    out = Path(os.environ["MCEG_RESULT"])
    groups = [s.split(",") for s in pairs]
    assert all(len(g)==2 for g in groups)
    assert len({j for g in groups for j in g})==2*len(groups)
    result = dict(labels=LABELS,groups=groups,runs={})
    for k,entries in zip(("A","B","both"),[*zip(*groups),sum(groups,[])]):
        t = combine(entries)
        assert len(t)==len(groups)
        d = differences(t)
        result["runs"][k] = dict(integrals=t,comparisons=d)
        for model,a in d.items():
            print(k,model,np.round(a["base"]["bf"],3),flush=True)
    out.with_name("odds.json").write_text(json.dumps(result))
    out.write_text(json.dumps(dict(summary="Column-specific log Bayes factors and prior sensitivity. Inspect weight, selection and seed checks before interpretation.")))


if __name__=="__main__":
    run(*sys.argv[1:])
